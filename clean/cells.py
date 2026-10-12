"""Stage 4: square cells on each seat patch, sized from the tool. Robot-agnostic.

Each patch is already flat in its own (u, v) frame (clean.surfaces); cells are CELL x CELL squares on that grid,
lifted onto the surface. A square becomes a cell when the patch covers at least MIN_FILL of it and it is not in a
crevice band. Each cell: id, patch, grid index (row along v, col along u), centre, outward normal, covered area,
4-neighbours, and the tool-pose tolerance (axis along -normal within tilt_tol, free spin about the axis).

    python -m clean.cells          -> build/clean/cells_<scan>.json + build/shots/clean_cells.png
"""
import json
import os

import numpy as np

from clean import surfaces
from clean.config import CONFIG, REPO, path

MIN_FILL = 0.3            # edge cells too: the footprint reaches past the cell


def make_cells(patches, cfg=CONFIG):
    cell = cfg['cell']
    k = int(round(cell / surfaces.GRID))
    cells = []
    for name in sorted(patches):
        p = patches[name]
        nrm = p.normals()
        good = p.mask & ~p.crevice
        nu, nv = good.shape[0] // k + 1, good.shape[1] // k + 1
        index = {}
        for a in range(nu):
            for b in range(nv):
                blk = good[a * k:(a + 1) * k, b * k:(b + 1) * k]
                if blk.size == 0 or blk.sum() < MIN_FILL * k * k:
                    continue
                ii, jj = np.nonzero(blk)
                i, j = a * k + int(round(ii.mean())), b * k + int(round(jj.mean()))
                if not good[i, j]:                                    # nearest covered grid point to the centroid
                    d = (ii - (i - a * k)) ** 2 + (jj - (j - b * k)) ** 2
                    i, j = a * k + ii[d.argmin()], b * k + jj[d.argmin()]
                c = p.point(i, j)
                n = nrm[i, j]
                index[(a, b)] = len(cells)
                cells.append(dict(id=len(cells), patch=name, row=int(b), col=int(a), p=c.round(5).tolist(),
                                  n=(n / np.linalg.norm(n)).round(5).tolist(),
                                  area=float(blk.sum() * surfaces.GRID ** 2), nbr=[]))
        for (a, b), cid in index.items():
            cells[cid]['nbr'] = [index[q] for q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)) if q in index]
    tol = dict(axis='-n', tilt=cfg['tool']['tilt_tol'], spin='free', standoff=cfg['tool']['standoff'])
    return dict(scan=cfg['scan'], cell=cell, tool=cfg['tool']['name'], tolerance=tol, cells=cells)


def save(data, cfg=CONFIG):
    f = path('cells_%s.json' % cfg['run'])
    json.dump(data, open(f, 'w'), indent=0)
    return f


def load(cfg=CONFIG):
    f = path('cells_%s.json' % cfg['run'])
    if not os.path.exists(f):
        data = make_cells(surfaces.load(cfg=cfg), cfg)
        save(data, cfg)
        return data
    return json.load(open(f))


def picture(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from clean import scene
    P = scene.capture_points()
    box = (P[:, 0] > -0.6) & (P[:, 0] < 0.8) & (np.abs(P[:, 1]) < 0.85) & (P[:, 2] > 0.35) & (P[:, 2] < 1.5)
    bg = P[box][::8]
    cols = {'passenger_bottom': '#2f7de1', 'passenger_back': '#e8833a', 'driver_bottom': '#3aa776',
            'driver_back': '#b05cc8'}
    h = data['cell'] / 2 * 0.92
    fig = plt.figure(figsize=(20, 9))
    for k, (el, az, title) in enumerate([(30, -55, 'from the passenger door'), (30, 55, 'from the driver door'),
                                         (88, -90, 'top down')]):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.scatter(*bg.T, s=0.2, c='#b9bec6', alpha=0.25)
        quads, fc = [], []
        for c in data['cells']:
            p, n = np.array(c['p']), np.array(c['n'])
            u = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            quads.append([p + h * (su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            fc.append(cols[c['patch']])
        ax.add_collection3d(Poly3DCollection(quads, facecolors=fc, edgecolors='white', linewidths=0.3))
        ax.set_xlim(-0.5, 0.75); ax.set_ylim(-0.8, 0.8); ax.set_zlim(0.4, 1.5)
        ax.set_box_aspect((1.25, 1.6, 1.1))
        ax.view_init(el, az)
        ax.set_title(title)
    counts = {}
    for c in data['cells']:
        counts[c['patch']] = counts.get(c['patch'], 0) + 1
    fig.suptitle('Cells (%d mm): ' % round(data['cell'] * 1000) + ', '.join('%s %d' % kv for kv in sorted(counts.items())))
    plt.tight_layout()
    f = os.path.join(REPO, 'build', 'shots', 'clean_cells.png')
    os.makedirs(os.path.dirname(f), exist_ok=True)
    plt.savefig(f, dpi=65)
    print('saved', f)


if __name__ == '__main__':
    d = make_cells(surfaces.load())
    print(save(d), len(d['cells']), 'cells')
    picture(d)
