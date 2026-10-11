"""Animation export for the splat viewer: one mesh per moving link (in its body frame) + per-frame link poses.

    export(model, data, arms, frames, tips, cleaning, out_dir, fps)

  frames:   list of dict side -> joint vector (arm.qadr order); missing sides stay parked
  tips:     list of tool-tip positions (m) for the animated arm, None where no tip matters
  cleaning: list of bools (brush on the surface: draw the trace)
Writes out_dir/anim_links.glb (nodes named after MuJoCo bodies, static frame as 'frame') and
out_dir/anim_motion.bin + anim_motion.json (float32: per frame, per body x y z qw qx qy qz; then tip xyz + flag).
"""
import json
import os

import mujoco
import numpy as np
import trimesh

COL = {'frame': [36, 80, 140, 255], 'arm': [34, 35, 38, 255], 'actuator': [12, 12, 13, 255],
       'yam': [196, 22, 36, 255], 'tool': [60, 110, 230, 255]}


def _geom_mesh_local(m, g):
    t, size = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        mesh = trimesh.Trimesh(v.copy(), f.copy(), process=False)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=24)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[10, 10])
    else:
        return None
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), m.geom_pos[g]
    mesh.apply_transform(T)                                   # geom frame -> body frame
    return mesh


def _role(m, g, body):
    nm = m.geom(g).name
    if m.geom_group[g] == 2:
        return 'frame'
    if m.geom_group[g] == 3 or nm.startswith(('shaft', 'pad')):
        return 'tool'
    if body.startswith(('L_', 'R_')):
        return 'yam'
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return 'actuator'
    return 'arm'


def moving_bodies(m):
    return [b for b in range(1, m.nbody)
            if m.body(b).name.endswith(('_L', '_R')) or m.body(b).name.startswith(('L_', 'R_'))]


def export(m, d, arms, frames, tips, cleaning, out_dir, fps=30):
    os.makedirs(out_dir, exist_ok=True)
    bodies = moving_bodies(m)
    scene = trimesh.Scene()
    # static frame in world coordinates
    fr = []
    for g in range(m.ngeom):
        if m.geom_group[g] == 2:
            mesh = _geom_mesh_local(m, g)
            if mesh is not None:
                T = np.eye(4)
                T[:3, :3] = d.geom_xmat[g].reshape(3, 3) if False else np.eye(3)
                fr.append(mesh)                               # frame body sits at the world origin
    if fr:
        mm = trimesh.util.concatenate(fr)
        mm.visual = trimesh.visual.ColorVisuals(mm, face_colors=np.tile(COL['frame'], (len(mm.faces), 1)))
        scene.add_geometry(mm, node_name='frame', geom_name='frame')
    # one node per moving body, vertices in the body frame, coloured per geom role
    for b in bodies:
        parts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b:
                continue
            mesh = _geom_mesh_local(m, g)
            if mesh is None:
                continue
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh, face_colors=np.tile(COL[_role(m, g, m.body(b).name)], (len(mesh.faces), 1)))
            parts.append(mesh)
        if parts:
            mm = trimesh.util.concatenate(parts)
            scene.add_geometry(mm, node_name=m.body(b).name, geom_name=m.body(b).name)
    scene.export(os.path.join(out_dir, 'anim_links.glb'))
    # motion: forward kinematics per frame
    park = {}
    import reach as R
    R.park(m, d, arms)
    for s, a in arms.items():
        park[s] = d.qpos[a.qadr].copy()
    rows = []
    for k, f in enumerate(frames):
        for s, a in arms.items():
            d.qpos[a.qadr] = f.get(s, park[s])
        mujoco.mj_kinematics(m, d)
        row = []
        for b in bodies:
            row += list(d.xpos[b]) + list(d.xquat[b])
        tip = tips[k] if tips[k] is not None else [0.0, 0.0, -10.0]
        row += list(tip) + [1.0 if cleaning[k] else 0.0]
        rows.append(row)
    arr = np.asarray(rows, np.float32)
    arr.tofile(os.path.join(out_dir, 'anim_motion.bin'))
    meta = dict(fps=fps, n_frames=len(frames), bodies=[m.body(b).name for b in bodies], stride=arr.shape[1],
                layout='per body: x y z qw qx qy qz; then tip x y z, cleaning flag')
    with open(os.path.join(out_dir, 'anim_motion.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh)
    return meta
