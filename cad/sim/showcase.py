"""Pick showcase poses from a reach study and check that sim and CAD agree.

    python cad/sim/showcase.py               -> build/showcase.json (read by cad/yam.py and cad/model.py)

Picks per side the reached target nearest to SHOW[side] (surface + point), so the Fusion model shows each arm doing
real, collision-free work. Checks the tool tip from the sim's joint vector against station_kin + yam.py.
"""
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402
import params as P  # noqa: E402
import reach as R  # noqa: E402
import station_kin as K  # noqa: E402

# side -> (surface, point mm) to show
SHOW = {'L': ('front floor L', (600, 450, 315)), 'R': ('rear bench cushion', (-850, -350, 595))}


def pick(res, side):
    surf, p = SHOW[side]
    cands = [r for r in res if r['ok'] and r['side'] == side and r['surface'] == surf]
    if not cands:
        cands = [r for r in res if r['ok'] and r['side'] == side]
    p = np.array(p) / 1000
    return min(cands, key=lambda r: np.linalg.norm(np.array(r['p']) - p))


def main():
    mount = P.ARM['yam_mount']
    res = json.load(open(os.path.join(EX.REPO, 'build', 'reach_%s.json' % mount), encoding='utf-8'))
    show = {}
    for side in ('L', 'R'):
        r = pick(res, side)
        show[side] = dict(K.pose_from_q(r['q'], r['tool']), surface=r['surface'], target=r['p'])
    with open(os.path.join(EX.REPO, 'build', 'showcase.json'), 'w', encoding='utf-8') as fh:
        json.dump(show, fh, indent=1)

    poses = {s: show[s] for s in show}
    spec = EX.build(poses)
    model = spec.compile()
    data = mujoco.MjData(model)
    arms = {s: R.Arm(model, s) for s in ('L', 'R')}
    for s, a in arms.items():
        r = pick(res, s)
        data.qpos[a.qadr] = r['q']
    mujoco.mj_forward(model, data)
    for s, a in arms.items():
        tip = data.site_xpos[a.site] * 1000
        print(s, show[s]['surface'], 'tool', show[s]['tool'], 'tip', tip.round(0), 'target',
              (np.array(show[s]['target']) * 1000).round(0),
              'pose x %.0f z %.0f yaw %.0f boom %.0f' % (show[s]['x'], show[s]['z'], show[s]['yaw'], show[s]['boom']))
    return show


if __name__ == '__main__':
    main()
