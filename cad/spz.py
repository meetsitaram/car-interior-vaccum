"""Read / write Niantic SPZ Gaussian splats (the Scaniverse splat export), numpy only.

Layout (gzip stream): 16-byte header <IIIBBBB = magic 'NGSP' (0x5053474e), version (2 or 3), n points,
SH degree, fractional bits, flags, reserved; then per-attribute blocks: positions (24-bit signed fixed point,
x/y/z, scale 2^-fractional_bits), alphas (u8, sigmoid(opacity) * 255), colours (u8 x3, SH DC * 0.15 * 255 + 127.5),
scales (u8 x3, log scale = s / 16 - 10), rotations (v2: u8 x3 = xyz of a unit quaternion with w >= 0;
v3: 4 bytes 'smallest three'), SH rest (u8, (v - 128) / 128).
Coordinates stay as stored in the file (the Scaniverse scan frame, Y up, same frame as the scan's .glb).
"""
import gzip
import struct

import numpy as np

MAGIC = 0x5053474E
SH_DIM = {0: 0, 1: 3, 2: 8, 3: 15}
SH_C0 = 0.28209479177387814


def read(path):
    raw = gzip.decompress(open(path, 'rb').read())
    magic, version, n, deg, frac, flags, _ = struct.unpack_from('<IIIBBBB', raw, 0)
    if magic != MAGIC:
        raise ValueError('not an SPZ file')
    o = 16
    p = np.frombuffer(raw, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int32)
    o += n * 9
    v = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    v = np.where(v & 0x800000, v - (1 << 24), v)
    xyz = v.astype(np.float32) / (1 << frac)
    alpha = np.frombuffer(raw, np.uint8, n, o).astype(np.float32) / 255.0
    o += n
    col = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3).astype(np.float32)
    o += n * 3
    dc = (col / 255.0 - 0.5) / 0.15
    sc = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3).astype(np.float32) / 16.0 - 10.0
    o += n * 3
    if version >= 3:
        r = np.frombuffer(raw, np.uint8, n * 4, o).reshape(n, 4)
        o += n * 4
        quat = _smallest_three(r)
    else:
        r = np.frombuffer(raw, np.uint8, n * 3, o).reshape(n, 3).astype(np.float32) / 127.5 - 1.0
        o += n * 3
        w = np.sqrt(np.clip(1.0 - (r ** 2).sum(1), 0, 1))
        quat = np.column_stack([w, r])                     # (w, x, y, z)
    dim = SH_DIM[deg]
    sh = None
    if dim:
        sh = (np.frombuffer(raw, np.uint8, n * dim * 3, o).reshape(n, dim, 3).astype(np.float32) - 128) / 128
    return dict(version=version, n=n, sh_degree=deg, flags=flags, xyz=xyz, alpha=alpha, dc=dc, log_scale=sc,
                quat=quat, sh=sh)


def _smallest_three(r):
    """SPZ v3 rotation: 2 bits index of the largest component, 3 x 10 bits (sign + 9-bit magnitude) for the rest."""
    bits = r[:, 0].astype(np.uint32) | (r[:, 1].astype(np.uint32) << 8) | (r[:, 2].astype(np.uint32) << 16) | \
        (r[:, 3].astype(np.uint32) << 24)
    largest = bits >> 30
    q = np.zeros((len(r), 4), np.float32)
    mask, c_max = (1 << 9) - 1, 1.0 / np.sqrt(2.0)
    rest = bits.copy()
    comps = []
    for _ in range(3):
        mag = (rest & mask).astype(np.float32) / mask * c_max
        neg = (rest >> 9) & 1
        comps.append(np.where(neg == 1, -mag, mag))
        rest = rest >> 10
    comps = comps[::-1]                                     # packed from the last component backwards
    out = np.zeros((len(r), 4), np.float32)                 # x, y, z, w order in the file
    for k in range(4):
        pass
    idx = np.arange(4)
    for i in range(len(r)) if False else []:
        pass
    # vectorised fill: for each largest index L, the other three components in increasing index order
    for L in range(4):
        sel = largest == L
        others = [j for j in range(4) if j != L]
        for c, j in zip(comps, others):
            out[sel, j] = c[sel]
        out[sel, L] = np.sqrt(np.clip(1.0 - (out[sel][:, others] ** 2).sum(1), 0, 1))
    return np.column_stack([out[:, 3], out[:, 0], out[:, 1], out[:, 2]])   # (w, x, y, z)


def write(path, s, version=2, frac=12):
    """Write splat dict s (fields as returned by read) as SPZ v2."""
    n = len(s['xyz'])
    fx = np.clip(np.round(s['xyz'] * (1 << frac)), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    fx = np.where(fx < 0, fx + (1 << 24), fx).astype(np.uint32)
    pos = np.stack([fx & 0xFF, (fx >> 8) & 0xFF, (fx >> 16) & 0xFF], -1).astype(np.uint8)
    alpha = np.clip(np.round(s['alpha'] * 255), 0, 255).astype(np.uint8)
    col = np.clip(np.round((s['dc'] * 0.15 + 0.5) * 255), 0, 255).astype(np.uint8)
    sc = np.clip(np.round((s['log_scale'] + 10.0) * 16), 0, 255).astype(np.uint8)
    q = s['quat'] / np.linalg.norm(s['quat'], axis=1, keepdims=True)
    q = np.where(q[:, :1] < 0, -q, q)
    rot = np.clip(np.round((q[:, 1:] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    deg = s['sh_degree'] if s.get('sh') is not None else 0
    parts = [struct.pack('<IIIBBBB', MAGIC, version, n, deg, frac, s.get('flags', 0), 0), pos.tobytes(),
             alpha.tobytes(), col.tobytes(), sc.tobytes(), rot.tobytes()]
    if deg:
        parts.append(np.clip(np.round(s['sh'] * 128 + 128), 0, 255).astype(np.uint8).tobytes())
    with open(path, 'wb') as fh:
        fh.write(gzip.compress(b''.join(parts), 9))


def subset(s, sel):
    out = dict(s)
    for k in ('xyz', 'alpha', 'dc', 'log_scale', 'quat'):
        out[k] = s[k][sel]
    if s.get('sh') is not None:
        out['sh'] = s['sh'][sel]
    out['n'] = int(np.count_nonzero(sel)) if sel.dtype == bool else len(sel)
    return out


def rgb(s):
    return np.clip(0.5 + SH_C0 * s['dc'], 0, 1)
