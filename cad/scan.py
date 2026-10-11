"""Bring a Scaniverse scan of the car (textured mesh export: .glb, Y-up, metres) into the repo frame.

    python cad/scan.py car_1                 -> assets/scans/car_1/params.json (the transform),
                                                assets/scans/car_1/aligned/*.obj + *.png (car only, repo frame, m)
                                                assets/scans/car_1/aligned/car_1.stl (mm, for Fusion)

Alignment (fitted once, written to params.json; re-fit with --fit):
  - ground: densest low band of the scan (the driveway) -> Z = 0;
  - yaw: the rotation that makes the body's side walls and ends sharpest in a 0.35-0.95 m height band (minimum
    entropy of the lateral + axial histograms); doors and garage clutter don't bias it;
  - origin: centre of the body box in that band; +X towards the rounded nose, Y left, Z up (repo frame).
Crop: the car with its open doors (|X| <= half length + 0.08 m, |Y| <= half width + 1.3 m, 0.03 m < Z < 2.2 m).

Note: the export's metadata JSON carries the scan's GPS position; it stays out of git (.gitignore).
"""
import json
import os
import sys

import numpy as np
import trimesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scan_dir(name):
    return os.path.join(REPO, 'assets', 'scans', name)


def load_world(name):
    """Scene geometries in the scan's own frame (node transforms applied), with their visuals."""
    s = trimesh.load(os.path.join(scan_dir(name), name + '.glb'))
    out = []
    for k, g in s.geometry.items():
        T = s.graph.get(s.graph.geometry_nodes[k][0])[0]
        m = g.copy()
        m.apply_transform(T)
        out.append((k, m))
    return out


def to_repo(params):
    """4x4: scan (Y-up, m) -> repo (Z-up, m, X nose, Y left, floor 0, car centre at the origin)."""
    # Y-up -> Z-up: (x, y, z) -> (x, -z, y), right-handed
    A = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    a = np.radians(params['yaw_deg'])
    ax, lat = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    R = np.eye(4)
    R[0, :2], R[1, :2] = ax, lat
    T = np.eye(4)
    T[:3, 3] = [-params['centre_t'], -params['centre_w'], -params['ground']]
    G = np.eye(4)
    G[2, 3] = 0.0
    # ground shift happens before the rotation in Z only; order: A, then Z shift, then rotate in plane, then centre
    S = np.eye(4)
    S[2, 3] = -params['ground_zup']
    return T @ R @ S @ A


def fit(name):
    geoms = load_world(name)
    pts = np.vstack([trimesh.sample.sample_surface(m, max(2000, len(m.faces) * 2))[0] for _, m in geoms])
    P = np.c_[pts[:, 0], -pts[:, 2], pts[:, 1]]
    h, e = np.histogram(P[:, 2], bins=400)
    ground = float(e[np.argmax(h[:120])] + (e[1] - e[0]) / 2)
    P[:, 2] -= ground
    # car neighbourhood: densest region in the 0.35-0.95 m band
    band = P[(P[:, 2] > 0.35) & (P[:, 2] < 0.95)]
    H, xe, ye = np.histogram2d(band[:, 0], band[:, 1], bins=60)
    i, j = np.unravel_index(np.argmax(H), H.shape)
    c0 = np.array([xe[i], ye[j]])
    Q = band[np.hypot(*(band[:, :2] - c0).T) < 2.8][:, :2]
    best = None
    for yaw in np.arange(0, 180, 0.25):
        a = np.radians(yaw)
        ax, lat = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        sc = 0
        for d in (lat, ax):
            hh, _ = np.histogram(Q @ d, bins=np.arange(-8, 8, 0.03))
            p = hh[hh > 0] / hh.sum()
            sc -= (p * np.log(p)).sum()
        if best is None or sc < best[0]:
            best = (sc, yaw)
    yaw = best[1]
    a = np.radians(yaw)
    ax, lat = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    t, w = Q @ ax, Q @ lat
    # body box: side-wall peaks across, end extremes along (within the walls)
    hw, ew = np.histogram(w, bins=np.arange(w.min(), w.max(), 0.02))
    i1 = np.argmax(hw)
    h2 = hw.copy()
    h2[max(0, i1 - 60):i1 + 60] = 0
    walls = sorted([ew[i1], ew[np.argmax(h2)]])
    inside = (w > walls[0] + 0.1) & (w < walls[1] - 0.1)
    ends = np.percentile(t[inside], [0.3, 99.7])
    # nose = the end whose outline is rounder: fewer points close to the end line
    near = lambda e_: np.sum(np.abs(t[inside] - e_) < 0.05)
    if near(ends[1]) > near(ends[0]):                     # flat hatch at +t: flip to put the nose at +X
        yaw = (yaw + 180) % 360
        a = np.radians(yaw)
        ax, lat = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        t, w = Q @ ax, Q @ lat
        walls = sorted([-walls[1], -walls[0]])
        ends = np.array([-ends[1], -ends[0]])
    params = dict(yaw_deg=float(yaw), ground_zup=ground, centre_t=float(ends.mean()), centre_w=float(np.mean(walls)),
                  length=float(ends[1] - ends[0]), width=float(walls[1] - walls[0]), ground=0.0)
    return params


def export(name, params):
    T = to_repo(params)
    out_dir = os.path.join(scan_dir(name), 'aligned')
    os.makedirs(out_dir, exist_ok=True)
    L2, W2 = params['length'] / 2 + 0.08, params['width'] / 2 + 1.3
    parts, all_mm = [], []
    zs = []
    for k, m in load_world(name):
        m = m.copy()
        m.apply_transform(T)
        c = m.triangles_center
        keep = (np.abs(c[:, 0]) < L2) & (np.abs(c[:, 1]) < W2) & (c[:, 2] > 0.03) & (c[:, 2] < 2.2)
        if keep.sum() < 50:
            continue
        sub = m.submesh([np.nonzero(keep)[0]], append=True)
        path = os.path.join(out_dir, '%s_%s.obj' % (name, k))
        # one .mtl per part: the default 'material.mtl' is shared and the last part overwrites it (LESSONS.md)
        files = trimesh.exchange.obj.export_obj(sub, include_texture=True, return_texture=True,
                                                mtl_name='%s_%s.mtl' % (name, k))
        text, extra = files
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(text)
        for fname, data in extra.items():
            with open(os.path.join(out_dir, fname), 'wb') as fh:
                fh.write(data)
        parts.append(dict(mesh=os.path.basename(path), faces=int(keep.sum())))
        zs.append(sub.vertices[:, 2].max())
        mm = sub.copy()
        mm.apply_scale(1000.0)
        all_mm.append(trimesh.Trimesh(mm.vertices, mm.faces, process=False))
    trimesh.util.concatenate(all_mm).export(os.path.join(out_dir, name + '.stl'))
    params['height'] = float(max(zs))
    params['parts'] = parts
    return params


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'car_1'
    pj = os.path.join(scan_dir(name), 'params.json')
    if '--fit' in sys.argv or not os.path.exists(pj):
        params = fit(name)
    else:
        params = json.load(open(pj, encoding='utf-8'))
    params = export(name, params)
    with open(pj, 'w', encoding='utf-8') as fh:
        json.dump(params, fh, indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}, indent=1))


if __name__ == '__main__':
    main()
