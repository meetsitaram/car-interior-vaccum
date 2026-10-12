"""M1 pictures and checks for the traversable space: slices coloured by label and zone, plus a timing test.

    python -m clean.viz_space          -> build/shots/clean_space_*.png, prints timing
"""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from clean import scene  # noqa: E402
from clean.config import REPO  # noqa: E402

COLORS = ['#1b1d22', '#7a3fb0', '#8a8f98', '#e0312b', '#f2a33a', '#cfe8d6']   # occ, lid, unknown, forbidden, buffer, safe
NAMES = ['occupied (capture)', 'roof lid (glass, roof)', 'unknown (never reachable)', 'forbidden < 10 mm',
         'buffer 10-30 mm', 'safe > 30 mm']


def classify(sp, P):
    """Per point: index into COLORS."""
    ijk = np.floor((P - sp.origin) / sp.voxel).astype(int)
    ijk = np.clip(ijk, 0, np.array(sp.labels.shape) - 1)
    lab = sp.labels[tuple(ijk.T)]
    out = np.select([lab == scene.OCC, lab == scene.LID, lab == scene.UNKNOWN], [0, 1, 2], 5)
    free = lab == scene.FREE
    d = sp.clearance(P[free])
    out[free] = np.where(d < sp.zones['forbidden_link'], 3, np.where(d < sp.zones['buffer'], 4, 5))
    return out


def slice_img(sp, axis, value, ranges, res=0.005):
    a, b = [i for i in range(3) if i != axis]
    ua = np.arange(ranges[0][0], ranges[0][1], res)
    ub = np.arange(ranges[1][0], ranges[1][1], res)
    A, B = np.meshgrid(ua, ub, indexing='xy')
    P = np.zeros((A.size, 3))
    P[:, axis], P[:, a], P[:, b] = value, A.ravel(), B.ravel()
    return classify(sp, P).reshape(A.shape), (ua[0], ua[-1], ub[0], ub[-1]), 'xyz'[a], 'xyz'[b]


def main():
    sp = scene.load()
    out = os.path.join(REPO, 'build', 'shots')
    os.makedirs(out, exist_ok=True)
    cm = ListedColormap(COLORS)
    views = [
        ('plan_z075', 2, 0.75, ((-2.7, 2.9), (-2.2, 2.2)), 'plan at z = 0.75 m (seat cushions)'),
        ('plan_z120', 2, 1.20, ((-2.7, 2.9), (-2.2, 2.2)), 'plan at z = 1.20 m (windows, door tops)'),
        ('side_yneg040', 1, -0.40, ((-2.7, 2.9), (0.0, 2.2)), 'section y = -0.40 m (passenger seats)'),
        ('cross_x030', 0, 0.30, ((-2.2, 2.2), (0.0, 2.2)), 'section x = 0.30 m (front seats, door gap)'),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(20, 13))
    for ax, (name, axis, val, rng, title) in zip(axs.ravel(), views):
        img, ext, la, lb = slice_img(sp, axis, val, rng)
        ax.imshow(img, origin='lower', extent=ext, cmap=cm, vmin=-0.5, vmax=5.5, interpolation='nearest')
        ax.set_title(title, fontsize=13)
        ax.set_xlabel(la + ' (m)')
        ax.set_ylabel(lb + ' (m)')
        ax.set_aspect('equal')
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc='lower center', ncol=6,
               fontsize=12)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    f = os.path.join(out, 'clean_space_slices.png')
    plt.savefig(f, dpi=70)
    print('saved', f)
    # timing: 1000 random points in the cabin box, and 1000 near the seats
    rng = np.random.default_rng(0)
    cab = rng.uniform([-1.5, -0.8, 0.3], [1.5, 0.8, 1.5], (1000, 3))
    sp.clearance(cab)
    for name, P in (('cabin', cab), ('near seats', rng.uniform([0.0, -0.6, 0.6], [0.6, -0.2, 0.9], (1000, 3)))):
        t = time.perf_counter()
        for _ in range(20):
            sp.clearance(P)
        print('clearance of 1000 points (%s): %.2f ms' % (name, (time.perf_counter() - t) / 20 * 1000))


if __name__ == '__main__':
    main()
