"""Manipulator reach map (stage 5 input), built once per manipulator + tool, in the manipulator's base frame.

Random joint samples within the posture limits -> tool working point and tool axis in the base frame -> keys
(voxel of the point, direction bin of the axis). Free spin about the tool axis means position + axis is the whole
task, so a 2-cm voxel x ~10-deg direction bin table answers "can the manipulator put the pipe here, pointing
there". Each key keeps one joint sample as an IK seed and a count (more samples = more ways to reach = better).

Query (inverse use): for a candidate base pose, transform cell targets into the base frame and look up the keys,
accepting any direction bin within the tilt tolerance.

    python -m clean.reachmap        -> build/clean/reachmap_<robot>.npz
"""
import os
import time

import numpy as np

from clean import robot as RB
from clean.config import CONFIG, path

VOX = 0.02
EXTENT = 0.95
NDIR = 400


def fib_dirs(n=NDIR):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


class ReachMap:
    def __init__(self, keys, seeds, counts, dirs, tol):
        self.keys, self.seeds, self.counts, self.dirs = keys, seeds, counts, dirs
        self.nv = int(2 * EXTENT / VOX)
        cosr = np.cos(tol + np.radians(6))                    # + half the bin spacing
        self.nbr = [np.nonzero(dirs @ d > cosr)[0] for d in dirs]
        w = max(len(b) for b in self.nbr)
        self.nbr_pad = np.array([np.r_[b, np.full(w - len(b), b[0])] for b in self.nbr])

    def query_fast(self, P, A):
        """Vectorised query: (reachable, seed index or -1, count) per row."""
        v, ok = self._vox(P)
        b = np.argmax(A @ self.dirs.T, axis=1)
        ks = v[:, None] * NDIR + self.nbr_pad[b]
        j = np.clip(np.searchsorted(self.keys, ks), 0, len(self.keys) - 1)
        hit = (self.keys[j] == ks) & ok[:, None]
        cnt = np.where(hit, self.counts[j], 0)
        reach = hit.any(1)
        best = j[np.arange(len(P)), np.argmax(cnt, 1)]
        return reach, np.where(reach, best, -1), cnt.sum(1)

    def _vox(self, P):
        g = np.floor((P + EXTENT) / VOX).astype(np.int64)
        ok = np.all((g >= 0) & (g < self.nv), 1)
        return (g[:, 0] * self.nv + g[:, 1]) * self.nv + g[:, 2], ok

    def query(self, P, A):
        """P, A: tool points and wanted tool axes in the base frame. Returns (reachable, seed index or -1, count)."""
        v, ok = self._vox(P)
        b = np.argmax(A @ self.dirs.T, axis=1)
        reach = np.zeros(len(P), bool)
        seed = np.full(len(P), -1)
        cnt = np.zeros(len(P), int)
        for i in np.nonzero(ok)[0]:
            ks = v[i] * NDIR + self.nbr[b[i]]
            j = np.searchsorted(self.keys, ks)
            j = np.clip(j, 0, len(self.keys) - 1)
            hit = self.keys[j] == ks
            if hit.any():
                jj = j[hit]
                reach[i] = True
                best = jj[np.argmax(self.counts[jj])]
                seed[i], cnt[i] = best, int(self.counts[jj].sum())
        return reach, seed, cnt


def build(name="station_yam", n=4000000, cfg=CONFIG, log=print):
    rob = RB.load(name)
    lo, hi = rob.posture_bounds()
    rng = np.random.default_rng(0)
    q = rob.rest_q(np.clip(np.zeros(len(rob.carrier)), lo[rob.carrier], hi[rob.carrier]))
    Q = rng.uniform(lo[rob.manip], hi[rob.manip], (n, len(rob.manip)))
    P, A = np.zeros((n, 3)), np.zeros((n, 3))
    t0 = time.time()
    for k in range(n):
        q[rob.manip] = Q[k]
        rob.set(q)
        bp, bR = rob.base_pose()
        tp, ta = rob.tool_pose()
        P[k], A[k] = bR.T @ (tp - bp), bR.T @ ta
    dirs = fib_dirs()
    nv = int(2 * EXTENT / VOX)
    g = np.floor((P + EXTENT) / VOX).astype(np.int64)
    ok = np.all((g >= 0) & (g < nv), 1)
    key = ((g[:, 0] * nv + g[:, 1]) * nv + g[:, 2]) * NDIR + np.argmax(A @ dirs.T, axis=1)
    key, Q = key[ok], Q[ok]
    keys, first, counts = np.unique(key, return_index=True, return_counts=True)
    f = path('reachmap_%s_%s.npz' % (name, CONFIG['tool']['name']))
    np.savez_compressed(f, keys=keys, seeds=Q[first].astype(np.float32), counts=counts.astype(np.int32), dirs=dirs)
    log('reach map %s: %d samples -> %d keys (%.0f s), tool points %.2f..%.2f m from the base' % (
        name, n, len(keys), time.time() - t0, np.linalg.norm(P, axis=1).min(), np.linalg.norm(P, axis=1).max()))
    return load(name, cfg)


def load(name='station_yam', cfg=CONFIG):
    f = path('reachmap_%s_%s.npz' % (name, CONFIG['tool']['name']))
    if not os.path.exists(f):
        return build(name, cfg=cfg)
    z = np.load(f)
    return ReachMap(z['keys'], z['seeds'].astype(np.float64), z['counts'], z['dirs'], cfg['tool']['tilt_tol'])


if __name__ == '__main__':
    build()
