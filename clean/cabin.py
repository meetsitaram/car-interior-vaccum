"""The cabin: the space inside the closed body sides, between the dash and the rear opening, floor to headliner.

Everything the planner calls 'interior' is inside this volume; open doors, door cards, hood, engine bay and the
outside are exterior. The body sides are measured from the capture per side (they need not be symmetric about
y = 0: the rav41 alignment leaves the car centre ~9 cm left of the repo y axis):
  half-width at the sill (z ~0.3-0.5), the beltline (z ~0.95-1.15) and the roof rail (z ~1.45-1.75), as high
  percentiles of |y - centre| at each height band, within the front/rear limits; linear in z between the bands.

    python -m clean.cabin           -> prints the measured cabin; build/clean/cabin_<scan>.json
"""
import json
import os

import numpy as np

from clean import scene
from clean.config import CONFIG, path

X_RANGE = (-1.6, 1.00)            # rear opening (behind the rear seat) .. windshield base (phase 1: nothing in front)
Z_RANGE = (0.50, 1.50)            # underside of the seat cushions .. headliner (phase 1: nothing below, no headliner)


# interior half-widths of the cabin (RAV4 XA50: shoulder room ~1.47 m), from the car's centre line
HALF = [(0.40, 0.76), (1.05, 0.73), (1.60, 0.64)]


def measure(scan=None, cfg=CONFIG):
    """Centre line = midpoint of the two front cushions (seats sit symmetric about the car's centre); walls =
    centre +- the interior half-widths. With the doors open there is no wall in the capture to measure."""
    from clean import surfaces
    sp = scene.load(scan, cfg)                       # cushions by ray casting directly (surfaces needs the cabin)
    yc = []
    for seat in ('passenger', 'driver'):
        H, _ = surfaces.ray_part(sp, surfaces.SEATS[seat], 'bottom')
        yc.append(float(np.median(H[:, 1])))
    centre = (yc[0] + yc[1]) / 2
    cab = dict(x=X_RANGE, z=Z_RANGE, centre=centre, cushion_y=yc,
               bands=[dict(z=z, left=centre + h, right=centre - h, centre=centre, half=h) for z, h in HALF])
    json.dump(cab, open(path('cabin_%s.json' % (scan or cfg['scan'])), 'w'), indent=1)
    return cab


def load(scan=None, cfg=CONFIG):
    f = path('cabin_%s.json' % (scan or cfg['scan']))
    return json.load(open(f)) if os.path.exists(f) else measure(scan, cfg)


def inside(P, cab=None, margin=0.0, wall=0.0):
    """True where P is inside the cabin: within the body sides minus the wall thickness and a margin, in x / z range."""
    cab = cab or load()
    P = np.atleast_2d(P)
    zs = [b['z'] for b in cab['bands']]
    left = np.interp(P[:, 2], zs, [b['left'] for b in cab['bands']]) - wall - margin
    right = np.interp(P[:, 2], zs, [b['right'] for b in cab['bands']]) + wall + margin
    return ((P[:, 1] < left) & (P[:, 1] > right) & (P[:, 0] > cab['x'][0] + margin) & (P[:, 0] < cab['x'][1] - margin)
            & (P[:, 2] > cab['z'][0]) & (P[:, 2] < cab['z'][1]))


if __name__ == '__main__':
    c = measure()
    print('cushion centres y %s -> car centre line y %+.3f' % (np.round(c['cushion_y'], 3), c['centre']))
    for b in c['bands']:
        print('z %.2f: left wall y %+.3f, right wall y %+.3f -> centre %+.3f, half-width %.3f' % (
            b['z'], b['left'], b['right'], b['centre'], b['half']))
