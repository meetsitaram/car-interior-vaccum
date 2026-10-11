"""3D coverage traversal of the scanned cabin, Roomba-style, inside the safety shell.

Surface: the faces of the aligned scan (cad/scan.py) that are inside the cabin box and face the cabin (a ray from
the face reaches a cabin viewpoint without hitting the scan). Their normals are flipped to point into the cabin.

Traversal (a slicer, like a 3D printer or a paint robot): the cabin surface is cut by parallel planes x = const,
spaced by the tool width minus OVERLAP. Each cut is a set of 3D polylines that follow the surface: across the
floor, over a cushion, up a seat back, across the headliner. Polylines are resampled every STEP mm, and the tool is
held along the local surface normal. Slices go in X order with alternating direction (boustrophedon), so
consecutive strokes are adjacent. A stroke is split where the tool changes (floor -> crevice nozzle, seats ->
brush, hard trim / headliner -> wipe), where it crosses the centreline (left arm left of Y = +OVERLAP_Y, right arm
right of -OVERLAP_Y), and at gaps.

Execution reuses coverage_path.run_patch: continuous IK along each stroke with the shell checked at every waypoint
and along every step, hops (lift - transit - land) where a stroke can't continue, misses logged.

    python cad/sim/coverage_scan.py [n_slices_limit]
        -> build/plan_scan.json, build/plan_scan_paths_<side>.stl, build/scan_cabin_targets.stl, summary
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import coverage_path as CP  # noqa: E402
import params as P  # noqa: E402
import scanshell  # noqa: E402

STEP = 40                # mm between waypoints along a stroke
OVERLAP = 0.2
OVERLAP_Y = 0.10         # m: both arms sweep a 0.2 m band around the centreline
SLICE_TOOL = 'vac_brush'  # slice spacing follows this tool's width; narrower tools get extra slices
# cabin box on the scan (m, repo frame): rear hatch to the dash, inside the body sides, sill to the roof
CABIN = dict(x=(-2.05, 1.05), y=(-0.86, 0.86), z=(0.30, 1.62))
EYES = [(0.3, 0, 0.95), (-0.6, 0, 0.95), (-1.5, 0, 0.9), (0.6, 0.35, 0.55), (0.6, -0.35, 0.55), (-0.5, 0.35, 0.5),
        (-0.5, -0.35, 0.5), (0.0, 0.35, 1.3), (0.0, -0.35, 1.3), (-1.0, 0, 1.3), (0.8, 0, 0.85)]


def tool_for(p, n):
    """Tool by geometry (the scan has no labels yet): floor -> crevice nozzle, seat surfaces -> brush, the rest
    (dash, trim, pillars, headliner, glass) -> dry wipe."""
    x, y, z = p
    if n[2] > 0.6 and z < 0.48:
        return 'vac_crevice'
    if z < 1.25 and x < 0.55 and (n[2] > 0.6 or abs(n[2]) < 0.6):
        return 'vac_brush'
    return 'wipe_dry'


def cabin_surface(model, data):
    """Submesh of cabin-facing scan faces, with normals oriented into the cabin."""
    import mujoco
    m = scanshell.scan_mesh(P.CAR_SOURCE.split(':', 1)[1])
    c = m.triangles_center
    inb = np.all([(c[:, i] > CABIN[k][0]) & (c[:, i] < CABIN[k][1]) for i, k in enumerate('xyz')], axis=0)
    idx = np.nonzero(inb)[0]
    fn = m.face_normals
    gid = np.zeros(1, np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    keep, flip = [], []
    for f in idx:
        for sgn in (1, -1):
            o = c[f] + sgn * fn[f] * 0.02
            seen = False
            for e in EYES:
                v = np.array(e) - o
                dist = np.linalg.norm(v)
                if np.dot(v, sgn * fn[f]) <= 0:
                    continue
                hit = mujoco.mj_ray(model, data, o, v / dist, groups, 1, -1, gid)
                if hit < 0 or hit > dist:
                    seen = True
                    break
            if seen:
                keep.append(f)
                flip.append(sgn)
                break
    sub = m.submesh([np.array(keep)], append=True)
    sub.fix_normals = False
    normals = m.face_normals[keep] * np.array(flip)[:, None]
    return sub, normals


def slices(sub, normals):
    """Boustrophedon strokes: list of dict(x, pts [(p, n)], tool, side)."""
    width = CP.TOOL_WIDTH[SLICE_TOOL] * (1 - OVERLAP) / 1000
    x0, x1 = CABIN['x']
    xs = np.arange(x0 + width / 2, x1, width)
    tree_c = trimesh.proximity.ProximityQuery(sub)
    strokes = []
    for k, x in enumerate(xs):
        lines = trimesh.intersections.mesh_plane(sub, [1, 0, 0], [x, 0, 0], return_faces=True)
        segs, faces = lines
        if len(segs) == 0:
            continue
        chains = chain_segments(segs, faces)
        # order chains around the cut (by mean y then z) and alternate direction per slice
        chains.sort(key=lambda ch: (np.mean(ch[0][:, 1]), np.mean(ch[0][:, 2])))
        if k % 2:
            chains = [(pts[::-1], fs[::-1]) for pts, fs in chains[::-1]]
        for pts, fs in chains:
            rs, rf = resample(pts, fs, STEP / 1000)
            run, cur = [], None
            for p, f in zip(rs, rf):
                n = normals[f]
                tool = tool_for(p, n)
                sides = ['L'] if p[1] > OVERLAP_Y else ['R'] if p[1] < -OVERLAP_Y else ['L', 'R']
                key = (tool, sides[0] if len(sides) == 1 else 'C')
                if cur is not None and key != cur and run:
                    strokes.append(dict(x=x, slice=k, pts=run, tool=cur[0], side=cur[1]))
                    run = []
                cur = key
                run.append(((p * 1000 + n * 15).tolist(), n.tolist()))     # 15 mm lift: nozzle lip / pad
            if run:
                strokes.append(dict(x=x, slice=k, pts=run, tool=cur[0], side=cur[1]))
    return strokes


def chain_segments(segs, faces, tol=1e-5):
    """Join plane-cut segments into polylines (each a (N,3) array and the face per point)."""
    from collections import defaultdict as dd
    key = lambda p: tuple(np.round(p / 1e-4).astype(int))
    adj = dd(list)
    for i, (a, b) in enumerate(segs):
        adj[key(a)].append((i, 0))
        adj[key(b)].append((i, 1))
    used = np.zeros(len(segs), bool)
    chains = []
    for i in range(len(segs)):
        if used[i]:
            continue
        used[i] = True
        pts, fs = [segs[i][0], segs[i][1]], [faces[i], faces[i]]
        for end in (1, 0):                                 # grow forward from b, then backward from a
            while True:
                tip = pts[-1] if end == 1 else pts[0]
                nxt = None
                for j, w in adj[key(tip)]:
                    if not used[j]:
                        nxt = (j, w)
                        break
                if nxt is None:
                    break
                j, w = nxt
                used[j] = True
                other = segs[j][1 - w]
                if end == 1:
                    pts.append(other)
                    fs.append(faces[j])
                else:
                    pts.insert(0, other)
                    fs.insert(0, faces[j])
        if len(pts) >= 2:
            chains.append((np.array(pts), np.array(fs)))
    return chains


def resample(pts, fs, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if d[-1] < step / 2:
        return pts[:1], fs[:1]
    s = np.arange(step / 2, d[-1], step)
    out = np.column_stack([np.interp(s, d, pts[:, i]) for i in range(3)])
    idx = np.clip(np.searchsorted(d, s) - 1, 0, len(fs) - 1)
    return out, fs[idx]


def patches_from(strokes, band=3):
    """Group strokes into patches (one tool, one side, a band of slices) for parallel execution; centre strokes
    go to both arms (best wins)."""
    groups = defaultdict(list)
    for s in strokes:
        groups[(s['tool'], s['side'], s['slice'] // band)].append(s)
    out = []
    for (tool, side, b), ss in groups.items():
        rows = [s['pts'] for s in ss]
        out.append(dict(part='%s %s' % (zone_of(ss), side), face='band %d' % b, tool=tool, rows=rows,
                        n_pts=sum(len(r) for r in rows), area=0.0, sides=('L', 'R') if side == 'C' else (side,)))
    return out


def zone_of(ss):
    p = np.mean([w[0] for s in ss for w in s['pts']], axis=0) / 1000
    if p[0] > 0.55:
        return 'dash'
    if p[0] > -0.55:
        return 'front row'
    if p[0] > -1.35:
        return 'rear row'
    return 'cargo'


def main(limit=None):
    import reach as R
    t0 = time.time()
    model, data, arms = R.load()
    sub, normals = cabin_surface(model, data)
    build = os.path.join(scanshell.REPO, 'build')
    s_mm = sub.copy()
    s_mm.apply_scale(1000)
    s_mm.export(os.path.join(build, 'scan_cabin_surface.stl'))
    strokes = slices(sub, normals)
    if limit:
        keep = sorted({s['slice'] for s in strokes})[:limit]
        strokes = [s for s in strokes if s['slice'] in keep]
    ps = patches_from(strokes)
    ps.sort(key=lambda p: CP.TOOL_ORDER.index(p['tool']))
    print('cabin surface %.1f m2 (%d faces), %d slices, %d strokes, %d waypoints, %d patches (%.0f s)' % (
        sub.area, len(sub.faces), len({s['slice'] for s in strokes}), len(strokes), sum(p['n_pts'] for p in ps),
        len(ps), time.time() - t0))
    print('waypoints by tool:', dict(Counter(t for p in ps for t in [p['tool']] * p['n_pts'])))
    jobs = [(p, p['sides']) for p in ps]
    with mp.Pool(int(os.environ.get('CIS_WORKERS', mp.cpu_count() - 2)), initializer=CP._init) as pool:
        plan = pool.map(CP._patch_job, jobs, chunksize=1)
    with open(os.path.join(build, 'plan_scan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh)
    stats, t_clean, t_move = CP.summarize(plan, model, data, arms, R)
    tot = sum(v[0] for v in stats.values()), sum(v[1] for v in stats.values())
    print('swept %d / %d waypoints (%.0f %%), shell %d mm, %.0f s' % (
        tot[0], tot[1], 100 * tot[0] / max(1, tot[1]), R.CLEAR * 1000, time.time() - t0))
    for k, (a, n, _) in sorted(stats.items()):
        print('  %-16s %5d / %5d  %3.0f %%' % (k, a, n, 100 * a / max(1, n)))
    for s in ('L', 'R'):
        print('arm %s: cleaning %.1f min, moves %.1f min' % (s, t_clean[s] / 60, t_move[s] / 60))
    CP.path_meshes(plan, model, data, arms, R, build)
    for s in ('L', 'R'):
        src = os.path.join(build, 'plan_paths_%s.stl' % s)
        if os.path.exists(src):
            os.replace(src, os.path.join(build, 'plan_scan_paths_%s.stl' % s))
    return plan


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
