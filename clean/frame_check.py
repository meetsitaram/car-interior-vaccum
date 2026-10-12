"""Arm-vs-frame clearance over a plan (the planner avoids only the car; this checks the station frame).

    CLEAN_TOOL=vac_pipe python -m clean.frame_check

Distance from every arm collision sphere to every frame geom (posts, struts, brackets, beams) over the plan."""
import json, sys, numpy as np, mujoco
sys.path.insert(0, '.')
from clean import robot as RB
rob = RB.load(side='R')
m, d = rob.m, rob.d
fg = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
fc = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)]
from clean.config import CONFIG, path
plan = json.load(open(path('plan_%s_R.json' % CONFIG['run'])))
worst = (1e9, None, None)
from collections import defaultdict
hits = defaultdict(int)
marks = plan['marks']
for k in range(0, len(plan['frames']), 3):
    rob.set(np.array(plan['frames'][k]))
    mujoco.mj_kinematics(m, d)
    c, r, _ = rob.spheres()
    sb = np.array([m.body(b).name for b in rob.sphere_bodies()])
    for g in fg:
        nm = m.geom(g).name or str(g)
        if any(t in nm for t in ('side_beam', 'rail_beam', 'linear_guide', 'rack', 'cable_tray')):
            continue                                   # the carriage rides on these by design
        R = d.geom_xmat[g].reshape(3, 3); lc = (c - d.geom_xpos[g]) @ R
        q = np.abs(lc) - m.geom_size[g]
        dist = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
        i = dist.argmin()
        if dist[i] < worst[0]: worst = (dist[i], (m.geom(g).name or str(g)) + ' vs ' + sb[i], k)
        if dist[i] < 0.03: hits[(m.geom(g).name or str(g)) + ' vs ' + sb[i]] += 1
    for g in fc:
        R = d.geom_xmat[g].reshape(3, 3); lc = (c - d.geom_xpos[g]) @ R
        h = m.geom_size[g][1]; rad = m.geom_size[g][0]
        z = np.clip(lc[:, 2], -h, h); dist = np.linalg.norm(lc - np.c_[0*z, 0*z, z], axis=1) - rad - r
        i = dist.argmin()
        if dist[i] < worst[0]: worst = (dist[i], (m.geom(g).name or str(g)) + ' vs ' + sb[i], k)
        if dist[i] < 0.03: hits[(m.geom(g).name or str(g)) + ' vs ' + sb[i]] += 1
print('closest arm-to-frame: %.0f mm (%s, frame %d of %d)' % (worst[0]*1000, worst[1], worst[2], len(plan['frames'])))
print('frame geoms within 30 mm (sampled frames):', dict(hits) or 'none')
print('phase of the worst frame:', [l for f_, l in marks if f_ <= worst[2]][-1])
