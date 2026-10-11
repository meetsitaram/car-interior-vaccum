"""A short, shell-checked demo motion for Isaac playback: isaac/demo_motion.json.

Per arm: parked (mast up, boom in) -> approach pose 100 mm above the seat -> brush stroke across the cushion
(continuous IK, safety shell >= reach.CLEAR at every waypoint and along every step) -> lift -> park. The left arm
brushes the front passenger seat, the right arm the rear bench, at the same time. Output: joint names (MuJoCo =
URDF names) and a list of frames at FPS, each a full joint vector.

    python cad/sim/demo_motion.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import coverage_path as CP  # noqa: E402
import plan_rrt as PR  # noqa: E402
import export_mjcf as EX  # noqa: E402
import reach as R  # noqa: E402

FPS = 24
STROKE_LEN = 0.25        # m
# side -> stroke start / end on the cushion (m, repo frame), surface normal, tool
STROKES = {'L': ((0.05, 0.40, 0.62), (-0.20, 0.40, 0.62), (0, 0, 1), 'vac_brush'),
           'R': ((-0.75, -0.35, 0.62), (-1.00, -0.35, 0.62), (0, 0, 1), 'vac_brush')}


def interp(qa, qb, seconds):
    n = max(2, int(seconds * FPS))
    return [list(qa + (qb - qa) * t) for t in np.linspace(0, 1, n)]


def main():
    model, data, arms = R.load()
    rng = np.random.default_rng(7)
    tracks = {}
    for side, (a, b, n, tool) in STROKES.items():
        arm = arms[side]
        R.park(model, data, arms)
        q_park = data.qpos[arm.qadr].copy()
        arm.set_tool(tool)
        r = R.solve(model, data, {side: arm}, dict(p=list(a), n=list(n), tool=tool), rng, seeds=16)
        if not r['ok']:
            raise SystemExit('%s: stroke start not reachable (%s)' % (side, R.why(r)))
        q_lift, q0 = np.array(r['approach']['q']), np.array(r['q'])
        # stroke: try four directions across the cushion, keep the longest continuous, shell-clear one
        best = None
        for d in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)):
            end = np.array(a) + np.array(d) * STROKE_LEN
            pts = [np.array(a) + (end - np.array(a)) * t for t in np.linspace(0, 1, 13)]
            stroke, q = [q0], q0
            for pt in pts[1:]:
                qn, good = CP.step_ik(R, model, data, arm, pt, np.array(n), q, iters=80)
                if not (good and PR.edge_clear(model, data, arm, q, qn)):
                    break
                stroke.append(qn)
                q = qn
            if best is None or len(stroke) > len(best[0]):
                best = (stroke, pts[:len(stroke)])
        stroke, pts = best
        print(side, 'stroke %d waypoints (%.0f mm)' % (len(stroke), 1000 * np.linalg.norm(pts[-1] - pts[0])))
        q_end_lift, ok_l = CP.step_ik(R, model, data, arm, pts[-1] + np.array(n) * R.APPROACH, np.array(n),
                                      stroke[-1], iters=120)
        if not (ok_l and PR.edge_clear(model, data, arm, stroke[-1], q_end_lift)):
            q_end_lift = q_lift if PR.edge_clear(model, data, arm, stroke[-1], q_lift) else stroke[-1]
        # transits are planned (RRT-Connect): a straight joint move from park cuts through the roof edge
        go = PR.plan(model, data, arm, q_park, q_lift, rng)
        back = PR.plan(model, data, arm, q_end_lift, q_park, rng)
        if go is None or back is None:
            raise SystemExit('%s: no collision-free transit found' % side)
        frames = [list(f) for f in PR.densify(go, FPS, 0.35)]
        frames += [list(f) for f in PR.densify([q_lift, q0], FPS, 0.08)]
        frames += [list(f) for f in PR.densify(stroke, FPS, 0.10)]
        frames += [list(f) for f in PR.densify([stroke[-1], q_end_lift], FPS, 0.08)]
        frames += [list(f) for f in PR.densify(back, FPS, 0.35)]
        # every frame: shell check
        worst = 1.0
        for f in frames:
            data.qpos[arm.qadr] = f
            import mujoco
            mujoco.mj_fwdPosition(model, data)
            worst = min(worst, R.shell_contacts(model, data, arm)[0])
        print(side, '%d frames, stroke %d waypoints, closest approach to the car %.0f mm' % (
            len(frames), len(stroke), worst * 1000))
        names = [model.joint(j).name for j in arm.jid]
        tracks[side] = dict(joints=names, frames=frames, tool=tool, min_clearance_m=worst)
    n = max(len(t['frames']) for t in tracks.values())
    for t in tracks.values():                               # hold the last pose so both tracks have n frames
        t['frames'] += [t['frames'][-1]] * (n - len(t['frames']))
    out = dict(fps=FPS, n_frames=n, joints=tracks['L']['joints'] + tracks['R']['joints'],
               frames=[tracks['L']['frames'][i] + tracks['R']['frames'][i] for i in range(n)],
               min_clearance_m={s: t['min_clearance_m'] for s, t in tracks.items()},
               tools={s: t['tool'] for s, t in tracks.items()})
    path = os.path.join(EX.REPO, 'isaac', 'demo_motion.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh)
    print(path, n, 'frames at', FPS, 'fps')


if __name__ == '__main__':
    main()
