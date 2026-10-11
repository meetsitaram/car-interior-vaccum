"""Coverage traces for the splat viewer: web/coverage.glb (from build/plan_scan.json, cad/sim/coverage_scan.py).

  - 'trace_L' / 'trace_R': the tool-tip paths the arms actually sweep (clean strokes), as thin tubes;
  - 'missed': every planned waypoint on the cabin surface that no arm reached, as small cubes.
With the splat hidden, the traces should read as the car's interior if coverage were complete; the missed cubes
show where it is not. Tool tips are recomputed by forward kinematics with the tool lengths the plan was made with
(PLAN_TOOL_TIP), so the traces sit where that plan put them.

    python cad/sim/export_coverage_web.py
"""
import json
import os
import sys

import mujoco
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402
import reach as R  # noqa: E402

PLAN = os.path.join(EX.REPO, 'build', 'plan_scan.json')
OUT = os.path.join(EX.REPO, 'web', 'coverage.glb')
PLAN_TOOL_TIP = {'vac_crevice': 320, 'vac_brush': 161, 'mop_wet': 124, 'wipe_dry': 120}   # lengths at plan time
COL = {'L': [40, 220, 90, 255], 'R': [245, 150, 30, 255], 'missed': [150, 156, 166, 255]}
REACHED_MM = 25.0


def main():
    plan = json.load(open(PLAN, encoding='utf-8'))
    model = EX.build().compile()
    data = mujoco.MjData(model)
    arms = {s: R.Arm(model, s) for s in ('L', 'R')}
    tubes = {'L': [], 'R': []}
    reached_pts, planned = [], []
    for pr in plan:
        planned += [w[0] for row in pr['rows'] for w in row]
        arm = arms[pr['side']]
        model.site_pos[arm.site] = [0, 0, PLAN_TOOL_TIP[pr['tool']] / 1000]
        for sg in pr['segs']:
            if sg['kind'] != 'clean':
                continue
            pts = []
            for q in sg['q']:
                data.qpos[arm.qadr] = q
                mujoco.mj_kinematics(model, data)
                pts.append(data.site_xpos[arm.site].copy())
            pts = np.array(pts)
            reached_pts.append(pts * 1000)
            for a, b in zip(pts[:-1], pts[1:]):
                if 1e-3 < np.linalg.norm(b - a) < 0.15:
                    tubes[pr['side']].append(trimesh.creation.cylinder(radius=0.005, segment=[a, b], sections=6))
            if len(pts) == 1:
                tubes[pr['side']].append(trimesh.creation.icosphere(subdivisions=0, radius=0.008).apply_translation(pts[0]))
    planned = np.array(planned)
    reached = np.vstack(reached_pts) if reached_pts else np.zeros((0, 3))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(reached).query(planned) if len(reached) else (np.full(len(planned), 1e9), None)
    missed = planned[d > REACHED_MM] / 1000
    scene = trimesh.Scene()
    for side, ts in tubes.items():
        if ts:
            mm = trimesh.util.concatenate(ts)
            mm.visual = trimesh.visual.ColorVisuals(mm, face_colors=np.tile(COL[side], (len(mm.faces), 1)))
            scene.add_geometry(mm, node_name='trace_' + side, geom_name='trace_' + side)
    if len(missed):
        cube = trimesh.creation.box(extents=[0.012] * 3)
        mm = trimesh.util.concatenate([cube.copy().apply_translation(p) for p in missed])
        mm.visual = trimesh.visual.ColorVisuals(mm, face_colors=np.tile(COL['missed'], (len(mm.faces), 1)))
        scene.add_geometry(mm, node_name='missed', geom_name='missed')
    scene.export(OUT)
    print('planned %d waypoints, reached %d (%.0f %%), missed %d; %s %.1f MB' % (
        len(planned), len(planned) - len(missed), 100 * (1 - len(missed) / len(planned)), len(missed), OUT,
        os.path.getsize(OUT) / 1e6))


if __name__ == '__main__':
    main()
