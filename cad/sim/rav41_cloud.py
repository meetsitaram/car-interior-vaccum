"""Collision cloud for the rav41 scan: solid, small Gaussian centres of the splat (repo frame), plus the
Scaniverse mesh sampled every SCAN_STEP when it lines up with the splat. Written to the scanshell cache so
scanshell.scan_points('rav41') / ScanShell(model, 'rav41', ...) use it.

Inputs, from the repo alone (no raw scan needed): rav41_shareable.spz (cropped to the car + slab, plate painted out)
and rav41_geometry.ply (the scan mesh, geometry only, cropped, already in the repo frame). The raw rav41.spz /
rav41.glb are used instead only when present and --raw is given.

    python cad/sim/rav41_cloud.py
"""
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import rav41_web as W  # noqa: E402
import scanshell as SS  # noqa: E402
import spz  # noqa: E402

CROP = dict(x=(-2.9, 2.95), y=(-2.0, 2.0), z=(0.02, 2.2))   # car + open doors and hatch; the floor is the plane


def main():
    M = W.scan_to_repo()
    np.random.seed(0)
    inb = lambda r: np.all([(r[:, i] > CROP[k][0]) & (r[:, i] < CROP[k][1]) for i, k in enumerate('xyz')], 0)
    d = os.path.join(W.REPO, 'assets', 'scans', 'rav41')
    raw = '--raw' in sys.argv and os.path.exists(os.path.join(d, 'rav41.spz'))
    s = spz.read(os.path.join(d, 'rav41.spz' if raw else 'rav41_shareable.spz'))
    keep = (s['alpha'] >= SS.SPLAT_MIN_ALPHA) & (np.exp(s['log_scale'].max(1)) <= SS.SPLAT_MAX_SCALE)
    sp = s['xyz'][keep].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    sp = sp[inb(sp)]
    if raw:
        mesh = trimesh.load(os.path.join(d, 'rav41.glb'), force='mesh')
        mesh.apply_transform(M)
    else:
        mesh = trimesh.load(os.path.join(d, 'rav41_geometry.ply'), force='mesh')   # already in the repo frame
    pts, _ = trimesh.sample.sample_surface_even(mesh, int(mesh.area / SS.SCAN_STEP ** 2), radius=SS.SCAN_STEP * 0.7)
    pts = pts[inb(pts)]
    dist = cKDTree(sp).query(pts[::20])[0]
    med = float(np.median(dist))
    print('splat %d pts, mesh %d pts, mesh-to-splat median %.1f mm' % (len(sp), len(pts), med * 1000))
    cloud = np.vstack([sp, pts]) if med < 0.03 else sp       # the mesh only counts when it is in the same frame
    np.save(os.path.join(W.REPO, 'build', 'scan_rav41_pts_v2.npy'), cloud)
    print('cloud', len(cloud), 'mesh used' if med < 0.03 else 'mesh NOT aligned, splat only')


if __name__ == '__main__':
    main()
