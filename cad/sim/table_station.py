"""Table-style cushion stations: the wrist tilt turns the YAM base to face UP a few cm above the cushion level,
beside / in front of / behind the cushion; the YAM then reaches over the cushion and brushes downward, the way it
works on a table (its natural workspace: brush flat anywhere 0.15-0.50 m around the base).

    python cad/sim/table_station.py      -> build/table_stations.json (clear stations, YAM-only coverage each)

1. Base placements: a grid around the cushion (front edge over the footwell, outboard edge over the sill, rear edge
   by the seat back, and the centre) at 5 and 10 cm above the local cushion height.
2. Outer-arm pose for each: exact kinematic solve (rail, column, yaw, boom, drop, shift, tilt) with the base axis
   straight up, then the outer arm + YAM base + first link must clear the car by reach.CLEAR.
3. Coverage: every sweep waypoint checked in parallel with the outer arm locked (cushion_down._pair).
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

NB = 7


def side_seeds(arm, b, yf, drop=0.05):
    """Outer-axis guesses for a sideways base at b (tilt 0: base axis along the boom, ~0.33 m beyond the boom end,
    at boom height minus the drop)."""
    import params as P
    s = 1 if arm.side == 'L' else -1
    ry = s * P.ARM['rail_y'] / 1000
    out = []
    for a in np.linspace(-0.3, 0.6, 10):
        r = (ry - b[1]) / (s * np.cos(a))
        q = np.zeros(arm.n)
        q[0] = b[0] - r * np.sin(a)
        q[1] = b[2] + drop + 0.13
        q[2] = a
        q[3] = r - 0.33
        q[4], q[5], q[6] = drop, 0.0, 0.0
        q[NB:] = yf
        if np.all(q[:NB] >= arm.lo[:NB]) and np.all(q[:NB] <= arm.hi[:NB]):
            out.append(q)
    return out


def up_seeds(arm, b, yf, drop=0.05):
    """Outer-axis guesses for a base at b facing up (tilt -90: base 0.06 m above the tilt axis)."""
    import params as P
    s = 1 if arm.side == 'L' else -1
    ry = s * P.ARM['rail_y'] / 1000
    out = []
    for a in np.linspace(-0.2, 0.6, 9):
        r = (ry - b[1]) / (s * np.cos(a))
        q = np.zeros(arm.n)
        q[0] = b[0] - r * np.sin(a)
        q[1] = b[2] - 0.06 + drop + 0.13
        q[2] = a
        q[3] = r - 0.27
        q[4], q[5], q[6] = drop, 0.0, np.radians(-90)
        q[NB:] = yf
        if np.all(q[:NB] >= arm.lo[:NB]) and np.all(q[:NB] <= arm.hi[:NB]):
            out.append(q)
    return out


def main():
    import cushion as CU
    import cushion_down as CD
    import cushion_sweep as CS
    import export_mjcf as EX
    import mujoco
    import reach as R
    import scanshell
    t0 = time.time()
    m, d, arms = R.load()
    arm = arms['R']
    arm.set_tool(CS.TOOL)
    scan = arm.scan
    cells = CU.cushion_cells(scanshell.scan_points('car_1'), 'R')
    P = np.array([c['p'] for c in cells])
    xmin, xmax, ymin, ymax = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    zc = float(np.median(P[:, 2]))
    yf = CD.folded_posture()
    up = np.array([0, 0, 1.0])
    # sideways base just past the cushion's door-side edge, 15-25 cm above it, facing across the cushion
    centre = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, zc])
    places = []
    for x in ((xmin + xmax) / 2 - 0.08, (xmin + xmax) / 2, (xmin + xmax) / 2 + 0.08):
        for yoff in (0.12, 0.20, 0.28):
            for dz in (0.15, 0.20, 0.25):
                places.append(np.array([x, ymin - yoff, zc + dz]))
    stations = []
    for b in places:
        best = None
        ax = centre - b
        ax[2] = 0
        ax /= np.linalg.norm(ax)                       # base axis: horizontal, towards the cushion centre
        for q0 in side_seeds(arm, b, yf):
            arm.scan = None
            q, ep, ea, _ = CD.solve_base(m, d, arm, q0.copy(), b, ax, iters=200)
            arm.scan = scan
            if ep > 0.015 or ea > 8:
                continue
            d.qpos[arm.qadr] = q
            mujoco.mj_fwdPosition(m, d)
            dm, _ = CD._outer_contacts(m, d, arm)
            if dm >= R.CLEAR and (best is None or dm > best[0]):
                best = (dm, q)
        print('base at (%.2f, %.2f, %.2f): %s' % (b[0], b[1], b[2],
              'clear station, %.0f mm' % (best[0] * 1000) if best else 'no clear station'), flush=True)
        if best:
            stations.append(dict(base=b.tolist(), q=best[1].tolist(), clear=best[0]))
    if not stations:
        raise SystemExit('no clear table-style station')
    rows = CS.strips(cells)
    pts = [(R.contact_point({'R': arm}, p, n).tolist(), n.tolist()) for row in rows for p, n in row]
    jobs = [(si, s['q'], 'R', p, n) for si, s in enumerate(stations) for p, n in pts]
    with mp.Pool(mp.cpu_count() - 2, initializer=CD._init) as pool:
        res = pool.map(CD._pair, jobs, chunksize=4)
    cnt = [0] * len(stations)
    for si, ok in res:
        cnt[si] += ok
    for s, c in zip(stations, cnt):
        s['reach'] = c
    stations.sort(key=lambda s: -s['reach'])
    for s in stations:
        print('base (%.2f, %.2f, %.2f): YAM alone reaches %d / %d cushion points (outer arm clear %.0f mm)' % (
            *s['base'], s['reach'], len(pts), s['clear'] * 1000))
    json.dump(stations, open(os.path.join(EX.REPO, 'build', 'side_stations.json'), 'w'))
    print('%.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
