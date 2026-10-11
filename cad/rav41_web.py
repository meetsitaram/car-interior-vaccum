"""rav41 (second, higher-quality Scaniverse capture): pin the alignment, crop to the car + driveway, split for the web.

Alignment (verified on build/shots/rav41_aligned.png): ground -1.376 (Z-up), car centre (0.10, 0.30), nose heading
199 deg in scan Z-up, driveway pitched 4.69 deg nose-up (levelled here). Crop = the concrete slab (lawn, weeds,
gravel strip, pole, fence and street dropped).

    python cad/rav41_web.py
"""
import json
import os
import sys

import numpy as np
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spz

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUND, CENTRE, HEADING = -1.376, (0.10, 0.30), 199.0
PLANE = (0.0820, -0.0052, 0.0509)              # driveway z = a x + b y + c in the yawed frame
SLAB = (-2.95, 3.3, -1.95, 1.98)    # the concrete slab in the repo frame: x min/max, y min/max
PLATE = (2.40, -0.13, 0.28, 0.44, 0.61)   # front licence plate: x min, y min/max, z min/max (repo frame)
DRIVEWAY = [(-4.35, 2.2), (-2.3, 2.5), (2.3, 2.6), (3.4, 1.3), (4.0, -3.8), (-3.3, -3.8)]   # scan Z-up plan


def scan_to_repo():
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                 # Y-up -> Z-up
    T = np.eye(4); T[:3, 3] = [-CENTRE[0], -CENTRE[1], -GROUND]
    d = np.radians(HEADING); u = [np.cos(d), np.sin(d)]
    Rz = np.eye(4); Rz[0, :2] = u; Rz[1, :2] = [-u[1], u[0]]
    th = np.arctan(PLANE[0])
    Ry = np.eye(4); Ry[0, [0, 2]] = [np.cos(th), np.sin(th)]; Ry[2, [0, 2]] = [-np.sin(th), np.cos(th)]
    L = np.eye(4); L[2, 3] = -PLANE[2] * np.cos(th)
    return L @ Ry @ Rz @ T @ A


def hide_plate(s, P):
    """Paint the front licence plate with the grille colour around it (so the asset can be shared): base colour = the
    median of the ring around the plate, view-dependent colour zeroed. Returns the number of Gaussians painted."""
    x0, y0, y1, z0, z1 = PLATE
    box = (P[:, 0] > x0) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)
    ring = ((P[:, 0] > x0) & (P[:, 1] > y0 - 0.15) & (P[:, 1] < y1 + 0.15) & (P[:, 2] > z0 - 0.1) & (P[:, 2] < z1 + 0.06)
            & ~box & (s['alpha'] > 0.3))
    s['dc'][box] = np.median(s['dc'][ring], 0)
    if s.get('sh') is not None:
        s['sh'][box] = 0.0
    return int(box.sum())


def main():
    s = spz.read(os.path.join(REPO, 'assets', 'scans', 'rav41', 'rav41.spz'))
    M = scan_to_repo()
    Z = np.c_[s['xyz'][:, 0], -s['xyz'][:, 2], s['xyz'][:, 1]]
    P = s['xyz'] @ M[:3, :3].T + M[:3, 3]
    painted = hide_plate(s, P)
    keep = Path(DRIVEWAY).contains_points(Z[:, :2]) & (P[:, 2] > -0.15) & (P[:, 2] < 2.2) & (s['alpha'] > 0.04)
    keep &= (P[:, 0] > SLAB[0]) & (P[:, 0] < SLAB[1]) & (P[:, 1] > SLAB[2]) & (P[:, 1] < SLAB[3])
    car = (np.abs(P[:, 0]) < 2.75) & (np.abs(P[:, 1]) < 1.95)       # open doors reach |y| 1.85 & (P[:, 2] > 0.06)
    roof = car & (P[:, 2] > 1.30) & (np.abs(P[:, 1]) < 1.02)
    spz.write(os.path.join(REPO, 'assets', 'scans', 'rav41', 'rav41_shareable.spz'), spz.subset(s, keep))  # full SH
    s['sh'] = None                                                     # degree 0: fits the artifact size budget
    out = os.path.join(REPO, 'web', 'rav41')
    os.makedirs(out, exist_ok=True)
    sizes = {}
    groups = dict(roof=keep & roof, ground=keep & ~car & (P[:, 2] < 0.25))   # off-car: the slab only
    body = np.flatnonzero(keep & car & ~roof)
    thirds = np.array_split(body[np.argsort(P[body, 0])], 3)          # rear / mid / front of the body
    for k, part in zip(('rear', 'mid', 'front'), thirds):
        groups[k] = np.zeros(len(P), bool); groups[k][part] = True
    sel = groups.pop('ground'); idx = np.flatnonzero(sel)                # two halves: each part under 15 MB as text
    for k, half in (('ground_a', idx[0::2]), ('ground_b', idx[1::2])):
        groups[k] = np.zeros(len(P), bool); groups[k][half] = True
    for k, sel in groups.items():
        f = os.path.join(out, 'rav41_%s.spz' % k)
        spz.write(f, spz.subset(s, sel))
        sizes[k] = (int(sel.sum()), round(os.path.getsize(f) / 1e6, 2))
    params = dict(scan='rav41', ground_zup=GROUND, centre_zup=CENTRE, heading_deg=HEADING, driveway_plane=PLANE,
                  pitch_deg=float(np.degrees(np.arctan(PLANE[0]))), length=4.60, width=1.83, ground=0.0,
                  scan_to_repo=M.tolist(), driveway_polygon_zup=DRIVEWAY)
    json.dump(params, open(os.path.join(REPO, 'assets', 'scans', 'rav41', 'params.json'), 'w'), indent=1)
    print('plate Gaussians painted', painted); print(json.dumps(sizes)); print(np.round(M, 6).tolist())


if __name__ == '__main__':
    main()
