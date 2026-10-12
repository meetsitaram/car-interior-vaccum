"""Stage 8: paint the seats where the nozzle passed, report coverage, export the animation for the web viewer.

Overlay mesh per patch from the 5 mm patch grid. For every cleaning frame, vertices within the footprint radius
of the pipe axis and within REACH of the mouth along the axis gain dose (seconds under the nozzle). Exports:
  web/clean/paint.glb          overlay meshes (one node per patch)
  web/clean/paint_first.bin    float32 per vertex: first frame painted (-1 = never), in paint.glb vertex order
  web/clean/paint_dose.bin     float32 per vertex: final dose (s)
  web/clean/anim_*             robot links + per-frame poses (cad/sim/anim_export), station blue, YAM yellow
  web/clean/report.json        coverage per patch, closest approaches, timing

    python -m clean.paint [R|L]
"""
import json
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from clean import cells as CL
from clean import robot as RB
from clean import surfaces
from clean.config import CONFIG, REPO, path

REACH = 0.025              # m beyond the mouth along the axis that still counts as cleaned (hover up to ~2 cm)
WEB_STEP = 3               # every 3rd frame goes to the web viewer (10 fps; keeps the page under 64 MB)
WEB = os.path.join(REPO, 'web', 'clean')


def overlay(p):
    """Vertices (grid points of the patch) and triangles of the patch, lifted 2 mm off the surface."""
    good = p.mask & ~p.crevice
    idx = -np.ones(good.shape, int)
    ii, jj = np.nonzero(good)
    idx[ii, jj] = np.arange(len(ii))
    nrm = p.normals()
    V = np.array([p.point(i, j) + 0.002 * nrm[i, j] for i, j in zip(ii, jj)])
    F = []
    for i, j in zip(ii, jj):
        if i + 1 < good.shape[0] and j + 1 < good.shape[1]:
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if min(a, b, c, d) >= 0:
                F += [[a, b, c], [a, c, d]]
    return V, np.array(F, int)


YAM_WHITE, JOINT_BLUE, JOINT_R = (236, 239, 243, 255), (30, 110, 235, 255), 0.045


BOOM_YELLOW, BOOM_BLACK = (168, 52, 6, 255), (16, 16, 18, 255)   # crane orange with black stripes


def boom_face_colors(name, V, F):
    """Crane-style telescopic boom: dark yellow with diagonal black hazard stripes. Per face rgba, or None when the
    body is not part of the boom. Boom stages run along their body's y axis; on the yaw body only the outer stage
    (beyond the yaw head, |y| > 0.19 m) is the boom."""
    is_stage = name.startswith('boom_') or name.startswith('boomstage')
    if not (is_stage or name.startswith('yaw_')):
        return None
    c = V[F].mean(1)
    on = np.ones(len(F), bool) if is_stage else np.abs(c[:, 1]) > 0.19
    if not on.any():
        return None
    u = np.floor((c[:, 1] + 0.8 * c[:, 2]) / 0.08).astype(int)      # bold diagonal bands: 8 cm black every 24 cm
    stripe = (u % 3 == 0) & on
    out = np.zeros((len(F), 4), np.uint8)
    out[on] = BOOM_YELLOW
    out[stripe] = BOOM_BLACK
    return out, on


def recolor_boom(glb):
    """Apply boom_face_colors to the boom bodies of an exported anim_links.glb (other faces keep their colour)."""
    sc = trimesh.load(glb, force='scene')
    for node in sc.graph.nodes_geometry:
        mesh = sc.geometry[sc.graph[node][1]]
        r = boom_face_colors(node, np.asarray(mesh.vertices), np.asarray(mesh.faces))
        if r is None:
            continue
        col, on = r
        fc = np.asarray(mesh.visual.face_colors).copy()
        fc[on] = col[on]
        mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=fc)
    sc.export(glb)


def recolor_yam(m, glb):
    """YAM links white, blue within JOINT_R of a joint (the actuators): contrast against the yellow seat map.
    Node meshes are in their body frames; joints sit at the body origin and at each child body's origin."""
    sc = trimesh.load(glb, force='scene')
    for node in sc.graph.nodes_geometry:
        name = node
        if not (name.startswith('R_') or name.startswith('L_')):
            continue
        try:
            b = m.body(name).id
        except KeyError:
            continue
        geom_name = sc.graph[node][1]
        mesh = sc.geometry[geom_name]
        hubs = [np.zeros(3)] + [m.body_pos[c].copy() for c in range(m.nbody) if m.body_parentid[c] == b]
        d = np.min([np.linalg.norm(mesh.vertices - h, axis=1) for h in hubs], axis=0)
        col = np.where((d < JOINT_R)[:, None], JOINT_BLUE, YAM_WHITE).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=col)
    sc.export(glb)


def run(side='R', cfg=CONFIG, log=print):
    sys.path.insert(0, os.path.join(REPO, 'cad', 'sim'))
    plan = json.load(open(path('plan_%s_%s.json' % (cfg['run'], side))))
    rob = RB.load(side=side)
    pats = surfaces.load(cfg=cfg)
    names = [n for n in sorted(pats) if n.startswith('passenger' if side == 'R' else 'driver')]
    meshes = {n: overlay(pats[n]) for n in names}
    Vall = np.vstack([meshes[n][0] for n in names])
    owner = np.concatenate([[k] * len(meshes[n][0]) for k, n in enumerate(names)])
    tree = cKDTree(Vall)
    first = np.full(len(Vall), -1.0, np.float32)
    dose = np.zeros(len(Vall), np.float32)
    r_fp = cfg['tool']['footprint'] / 2
    tips = []
    frames = [np.array(q) for q in plan['frames']]
    for k, (q, cl) in enumerate(zip(frames, plan['cleaning'])):
        rob.set(q)
        tp, ta = rob.tool_pose()
        tips.append(tp.tolist())
        if not cl:
            continue
        cand = tree.query_ball_point(tp + 0.5 * REACH * ta, r_fp + REACH)
        if not cand:
            continue
        v = Vall[cand] - tp
        along = v @ ta
        lateral = np.linalg.norm(v - along[:, None] * ta, axis=1)
        hit = np.array(cand)[(lateral <= r_fp) & (along > -0.01) & (along < REACH)]
        dose[hit] += 1.0 / plan['fps']
        new = hit[first[hit] < 0]
        first[new] = k
    cov = {n: float(np.mean(dose[owner == k] > 0)) for k, n in enumerate(names)}
    total = float(np.mean(dose > 0))
    # export overlay + paint data
    os.makedirs(WEB, exist_ok=True)
    scene = trimesh.Scene()
    for n in names:
        V, F = meshes[n]
        scene.add_geometry(trimesh.Trimesh(V, F, process=False), node_name=n, geom_name=n)
    scene.export(os.path.join(WEB, 'paint.glb'))
    first.tofile(os.path.join(WEB, 'paint_first.bin'))
    dose.tofile(os.path.join(WEB, 'paint_dose.bin'))
    # robot animation with the user's colours: station blue, YAM yellow
    import anim_export as AE
    import reach as R
    AE.COL.update({'frame': [28, 78, 168, 255], 'arm': [36, 104, 214, 255], 'actuator': [18, 52, 120, 255],
                   'yam': [246, 196, 18, 255], 'tool': [70, 74, 82, 255]})
    arm = R.Arm(rob.m, side)
    from clean.config import register_sim_tool
    arm.set_tool(register_sim_tool(cfg))
    arms = {side: arm}
    # reach.Arm joint order == robot.names for this station (carrier then YAM)
    assert [rob.m.joint(j).name for j in arm.jid] == rob.names
    # the other side's arm is idle in this run: show it parked (column up, boom in, YAM folded), not at zero joints
    other = 'L' if side == 'R' else 'R'
    rob_o = RB.load(side=other, model=rob.m, data=rob.d)
    arm_o = R.Arm(rob.m, other)
    arms[other] = arm_o
    q_other = rob_o.park_q()
    class _Q:                                                   # what anim_export reads from an arm, incl. mimic joints
        def __init__(self, qadr, side):
            self.qadr, self.side = np.asarray(qadr), side
            self.n = len(qadr)
            self.lo, self.hi = np.full(self.n, -1e9), np.full(self.n, 1e9)
    adr_s, _ = rob.full_qpos(frames[0])
    adr_o, val_o = rob_o.full_qpos(q_other)
    arms = {side: _Q(adr_s, side), other: _Q(adr_o, other)}
    frames = [rob.full_qpos(q)[1] for q in frames]
    q_other = val_o
    st = WEB_STEP                                               # web playback at fps / WEB_STEP (file size)
    AE.export(rob.m, rob.d, arms, [{side: q, other: q_other} for q in frames[::st]], tips[::st], plan['cleaning'][::st], WEB,
              plan['fps'] / st)
    np.where(first >= 0, np.floor(first / st), -1).astype(np.float32).tofile(os.path.join(WEB, 'paint_first.bin'))
    recolor_yam(rob.m, os.path.join(WEB, 'anim_links.glb'))
    recolor_boom(os.path.join(WEB, 'anim_links.glb'))
    mj = json.load(open(os.path.join(WEB, 'anim_motion.json')))
    rep = dict(side=side, scan=cfg['scan'], coverage=cov, coverage_total=total, frames=len(frames),
               seconds=plan['seconds'], min_link_mm=plan['min_link_mm'], min_tip_mm=plan['min_tip_mm'],
               stats=plan['stats'], vertices={n: len(meshes[n][0]) for n in names},
               footprint_mm=cfg['tool']['footprint'] * 1000, cell_mm=cfg['cell'] * 1000)
    mj['marks'], mj['report'], mj['paint_patches'] = plan['marks'], rep, names
    mj['interior_frame'], mj['exit_frame'] = plan.get('interior_frame', 0) // st, plan.get('exit_frame', len(frames)) // st
    mj['marks'] = [(int(k) // st, lab) for k, lab in plan['marks']]
    json.dump(mj, open(os.path.join(WEB, 'anim_motion.json'), 'w'))
    json.dump(rep, open(os.path.join(WEB, 'report.json'), 'w'), indent=1)
    log('painted: %s, total %.1f %% (%d frames, %.0f s); closest link %.1f mm, pipe mouth %.1f mm' % (
        {n: '%.1f %%' % (100 * c) for n, c in cov.items()}, 100 * total, len(frames), plan['seconds'],
        plan['min_link_mm'], plan['min_tip_mm']))
    return rep


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'R')
