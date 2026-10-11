"""Whole-interior coverage with the safety shell (reach.py), roof on, doors open.

Targets are sampled automatically from every face of every interior part of the car model (seats, floor, mats,
sills, pillars, dash, console, glass inside, headliner, door cards), every SPACING mm. A sample is kept when it
is exposed (not inside another part) and faces the cabin: a ray from it reaches at least one cabin viewpoint
without hitting the car. This drops exterior faces such as the windshield's outside or the underside of the
floor. Each point gets the tool its material needs and is solved on all cores.

    python cad/sim/coverage.py               -> build/coverage.json, summary by part and by reason;
                                                build/coverage_ok.stl / coverage_miss.stl markers for Fusion
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import model as M  # noqa: E402
import params as P  # noqa: E402

SPACING = 80             # mm between samples on a face
LIFT = 15                # mm: target point sits this far off the surface (nozzle lip / pad thickness)
C = P.CAR
hw = C['width'] / 2

INTERIOR = ('floor pan', 'toe board', 'rear seat pan', 'firewall', 'sill trim', 'A pillar', 'B pillar', 'C pillar',
            'roof rail', 'headliner', 'windshield', 'rear glass', 'dashboard', 'centre stack', 'centre console',
            'steering', 'front seat', 'rear bench', 'rear headrests', 'package shelf', 'front mat', 'rear mat',
            'door card', 'window')
TOOL_BY_LOOK = {'carpet': 'vac_crevice', 'mat': 'vac_crevice', 'seat': 'vac_brush', 'headliner': 'wipe_dry',
                'glass': 'mop_wet', 'dash': 'wipe_dry', 'black plastic': 'wipe_dry', 'car paint': 'wipe_dry'}
# cabin viewpoints (mm): front and rear cabin, footwells, under-dash, door openings, high under the roof
EYES = [(250, 0, 900), (-650, 0, 900), (550, 380, 520), (550, -380, 520), (-560, 380, 450), (-560, -380, 450),
        (700, 0, 650), (350, 0, 1250), (-700, 0, 1250), (400, 820, 800), (400, -820, 800), (-600, 820, 800),
        (-600, -820, 800), (-1350, 0, 1150), (100, 380, 1150), (100, -380, 1150)]


# ---------------------------------------------------------------- geometry of the model's primitives (mm)

def box_frame(shape):
    _, c, (ax, ay), size = shape
    ax, ay = np.array(ax, float), np.array(ay, float)
    return np.array(c, float), np.stack([ax, ay, np.cross(ax, ay)]), np.array(size, float) / 2


def inside(shape, p, pad=0.0):
    if shape[0] == 'box':
        c, R, h = box_frame(shape)
        return bool(np.all(np.abs(R @ (p - c)) <= h + pad))
    if shape[0] == 'cyl':
        _, a, b, r0, r1 = shape
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        t = np.dot(p - a, d) / np.dot(d, d)
        if t < 0 or t > 1:
            return False
        return bool(np.linalg.norm(p - (a + t * d)) <= r0 + (r1 - r0) * t + pad)
    return False


def in_piece(piece, p, pad=0.0):
    return any(inside(s, p, pad) for s in piece.shapes) and not any(inside(s, p) for s in piece.cuts)


def face_samples(shape):
    """(point, outward normal) on the faces of a box, or the side of a cylinder."""
    out = []
    if shape[0] == 'box':
        c, R, h = box_frame(shape)
        for k in range(3):
            for sgn in (1, -1):
                i, j = [a for a in range(3) if a != k]
                ni, nj = max(1, int(2 * h[i] // SPACING) + 1), max(1, int(2 * h[j] // SPACING) + 1)
                for u in np.linspace(-h[i] * 0.95, h[i] * 0.95, ni):
                    for v in np.linspace(-h[j] * 0.95, h[j] * 0.95, nj):
                        loc = np.zeros(3)
                        loc[k], loc[i], loc[j] = sgn * h[k], u, v
                        out.append((c + R.T @ loc, sgn * R[k]))
    elif shape[0] == 'cyl':
        _, a, b, r0, r1 = shape
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        L = np.linalg.norm(d)
        ez = d / L
        ex = np.cross(ez, [1, 0, 0] if abs(ez[0]) < 0.9 else [0, 1, 0])
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        r = max(r0, r1)
        nt, na = max(2, int(L // SPACING) + 1), max(6, int(2 * math.pi * r // SPACING))
        for t in np.linspace(0.05, 0.95, nt):
            rr = r0 + (r1 - r0) * t
            for k in range(na):
                ang = 2 * math.pi * k / na
                n = math.cos(ang) * ex + math.sin(ang) * ey
                out.append((a + t * d + rr * n, n))
    return out


def sample_targets(model, data):
    import mujoco
    m = M.Model()
    M.car(m)
    car = m.pieces
    pts = []
    for piece in car:
        if not piece.name.startswith(INTERIOR):
            continue
        tool = TOOL_BY_LOOK.get(piece.look, 'wipe_dry')
        for s in piece.shapes:
            for p, n in face_samples(s):
                q = p + n * 5
                if any(in_piece(o, q) for o in car):           # buried in this or another part
                    continue
                if not (-1700 < p[0] < 1000 and abs(p[1]) < hw + 1000 and C['floor_z'] - 20 < p[2] < C['roof_z']):
                    continue
                pts.append((piece.name, tool, p, n))
    # faces the cabin: a ray from just off the surface reaches a viewpoint without hitting the car (group 0)
    keep = []
    gid = np.zeros(1, np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    for name, tool, p, n in pts:
        o = (p + n * 20) / 1000
        for e in EYES:
            v = np.array(e) / 1000 - o
            dist = np.linalg.norm(v)
            if np.dot(v, n) <= 0:
                continue
            hit = mujoco.mj_ray(model, data, o, v / dist, groups, 1, -1, gid)
            if hit < 0 or hit > dist:
                keep.append(dict(surface=name, tool=tool, p=((p + n * LIFT) / 1000).tolist(), n=n.tolist()))
                break
    return keep


# ---------------------------------------------------------------- solving (parallel)

_W = {}


def _init():
    import reach as R
    _W['R'] = R
    _W['m'], _W['d'], _W['arms'] = R.load()
    _W['rng'] = np.random.default_rng(os.getpid())


def _solve(t):
    R = _W['R']
    r = R.solve(_W['m'], _W['d'], _W['arms'], t, _W['rng'])
    r['why'] = R.why(r)
    return dict(t, **r)


def markers(res, path_ok, path_miss, size=22.0):
    """Small cubes at the targets (mm), green / red meshes for Fusion."""
    import trimesh
    for path, sel in ((path_ok, True), (path_miss, False)):
        cubes = [trimesh.creation.box(extents=[size] * 3, transform=trimesh.transformations.translation_matrix(
                 np.array(r['p']) * 1000)) for r in res if r['ok'] == sel]
        if cubes:
            trimesh.util.concatenate(cubes).export(path)


def main(limit=None):
    import reach as R
    t0 = time.time()
    model, data, _ = R.load()
    targets = sample_targets(model, data)
    if limit:
        targets = targets[::max(1, len(targets) // limit)]
    print('%d targets on %d parts (%.0f s)' % (len(targets), len({t['surface'] for t in targets}), time.time() - t0))
    with mp.Pool(int(os.environ.get('CIS_WORKERS', mp.cpu_count() - 2)), initializer=_init) as pool:
        res = pool.map(_solve, targets, chunksize=4)
    build = os.path.join(M.REPO, 'build')
    tag = os.environ.get('CIS_TAG', '')
    with open(os.path.join(build, 'coverage%s.json' % tag), 'w', encoding='utf-8') as fh:
        json.dump(res, fh)
    markers(res, os.path.join(build, 'coverage%s_ok.stl' % tag), os.path.join(build, 'coverage%s_miss.stl' % tag))
    ok = sum(r['ok'] for r in res)
    print('covered %d / %d (%.0f %%) with a %d mm safety shell and a %d mm straight approach, %.0f s' % (
        ok, len(res), 100 * ok / len(res), R.CLEAR * 1000, R.APPROACH * 1000, time.time() - t0))
    print('misses by reason:', dict(Counter(r['why'] for r in res if not r['ok'])))
    by = defaultdict(lambda: [0, 0])
    for r in res:
        key = r['surface'].rstrip(' LR') if r['surface'][-2:] in (' L', ' R') else r['surface']
        by[key][0] += r['ok']
        by[key][1] += 1
    for k, (a, n) in sorted(by.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print('  %-22s %4d / %4d  %3.0f %%' % (k, a, n, 100 * a / n))
    worst = min((r['clear'] for r in res if r['ok']), default=None)
    print('closest approach of any arm part to the car in accepted poses: %.0f mm' % (worst * 1000))
    return res


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
