"""Seat-cushion proof of concept: find a front seat cushion in the scan, test reach, plan a full sweep.

Cushion extraction (scan mesh + splat points, scanshell cloud): a height map over the front seat area (cell CELL)
from the top layer of points between 0.45 and 0.90 m; cushion cells are those at cushion height (0.58-0.82 m),
locally flat (height step to neighbours < SLOPE_MAX), in the largest connected region. Normals come from a plane
fit over each cell's neighbourhood.

    python cad/sim/cushion.py reach      -> fraction of each front cushion each arm reaches (parallel), JSON in build/
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import export_mjcf as EX  # noqa: E402
import scanshell  # noqa: E402

CELL = 0.03              # m
SLOPE_MAX = 0.025        # m height step between neighbouring cells
SEATS = {'L': dict(x=(-0.55, 0.40), y=(0.12, 0.72)),     # driver seat (left-hand drive: +Y)
         'R': dict(x=(-0.55, 0.40), y=(-0.72, -0.12))}   # front passenger seat


def heightmap(cloud, box, z=(0.45, 0.90)):
    xs = np.arange(box['x'][0], box['x'][1], CELL)
    ys = np.arange(box['y'][0], box['y'][1], CELL)
    sel = (cloud[:, 0] >= xs[0]) & (cloud[:, 0] < xs[-1] + CELL) & (cloud[:, 1] >= ys[0]) & \
        (cloud[:, 1] < ys[-1] + CELL) & (cloud[:, 2] > z[0]) & (cloud[:, 2] < z[1])
    p = cloud[sel]
    ix = ((p[:, 0] - xs[0]) / CELL).astype(int)
    iy = ((p[:, 1] - ys[0]) / CELL).astype(int)
    H = np.full((len(xs), len(ys)), np.nan)
    order = np.lexsort((p[:, 2], iy, ix))
    p, ix, iy = p[order], ix[order], iy[order]
    keys = ix * 10000 + iy
    starts = np.r_[0, np.nonzero(np.diff(keys))[0] + 1]
    ends = np.r_[starts[1:], len(keys)]
    for a, b in zip(starts, ends):
        if b - a >= 6:
            H[ix[a], iy[a]] = np.percentile(p[a:b, 2], 95)
    return xs, ys, H


def cushion_cells(cloud, side, box=None, h=(0.58, 0.82)):
    xs, ys, H = heightmap(cloud, box or SEATS[side])
    ok = (H > h[0]) & (H < h[1])
    Hf = np.where(np.isnan(H), 0, H)
    flat = np.ones_like(ok)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.roll(np.roll(Hf, dx, 0), dy, 1)
        flat &= np.abs(nb - Hf) < SLOPE_MAX
    mask = ok & flat & ~np.isnan(H)
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    big = 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    mask = lab == big
    out = []
    for i, j in zip(*np.nonzero(mask)):
        nb = [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
              if 0 <= i + a < len(xs) and 0 <= j + b < len(ys) and mask[i + a, j + b]]
        P = np.array([(xs[a] + CELL / 2, ys[b] + CELL / 2, H[a, b]) for a, b in nb])
        n_ = np.array([0, 0, 1.0])
        if len(P) >= 4:
            c = P - P.mean(0)
            n_ = np.linalg.svd(c)[2][-1]
            n_ = n_ if n_[2] > 0 else -n_
        out.append(dict(p=[xs[i] + CELL / 2, ys[j] + CELL / 2, float(H[i, j])], n=n_.tolist(), ij=[int(i), int(j)]))
    return out


_W = {}


def _init():
    import reach as R
    _W['R'] = R
    _W['m'], _W['d'], _W['arms'] = R.load()
    _W['rng'] = np.random.default_rng(os.getpid())


def _solve(job):
    side, t = job
    R, m, d, arms = _W['R'], _W['m'], _W['d'], _W['arms']
    R.park(m, d, arms)
    r = R.solve(m, d, {side: arms[side]}, dict(p=t['p'], n=t['n'], tool='vac_brush'), _W['rng'], seeds=8)
    return dict(side=side, target=t, ok=r['ok'], why=R.why(r), q=r['q'], clear=r['clear'],
                approach=r['approach'], p_contact=r.get('p_contact'))


def _presolve(job):
    """(key, side, p, n) -> fresh shell-checked solve for one sweep waypoint (used by cushion_sweep)."""
    key, side, p, n = job
    R, m, d, arms = _W['R'], _W['m'], _W['d'], _W['arms']
    R.park(m, d, arms)
    r = R.solve(m, d, {side: arms[side]}, dict(p=list(p), n=list(n), tool='vac_brush'), _W['rng'], seeds=8)
    return key, r


def reach_test(step=3):
    cloud = scanshell.scan_points('car_1')
    jobs, sizes = [], {}
    for side in ('L', 'R'):
        cells = cushion_cells(cloud, side)
        sizes[side] = len(cells)
        jobs += [(side, c) for c in cells if c['ij'][0] % step == 0 and c['ij'][1] % step == 0]
    print('cushion cells:', sizes, '-> testing', len(jobs), 'points')
    with mp.Pool(int(os.environ.get('CIS_WORKERS', mp.cpu_count() - 2)), initializer=_init) as pool:
        res = pool.map(_solve, jobs, chunksize=1)
    for side in ('L', 'R'):
        rs = [r for r in res if r['side'] == side]
        ok = sum(r['ok'] for r in rs)
        print('%s cushion: %d / %d reached (%.0f %%); misses %s' % (
            side, ok, len(rs), 100 * ok / max(1, len(rs)),
            dict(__import__('collections').Counter(r['why'] for r in rs if not r['ok']))))
    with open(os.path.join(EX.REPO, 'build', 'cushion_reach.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(sizes=sizes, results=res), fh)
    return res


if __name__ == '__main__':
    if sys.argv[1:] == ['reach']:
        reach_test()
    else:
        cloud = scanshell.scan_points('car_1')
        for s in ('L', 'R'):
            c = cushion_cells(cloud, s)
            P = np.array([x['p'] for x in c])
            print(s, len(c), 'cells', 'x %.2f..%.2f y %.2f..%.2f z %.3f..%.3f' % (
                P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), P[:, 2].min(), P[:, 2].max()))
