"""Pose the two YAM arms (i2rt yam.xml, MIT) at their boom tips and write posed meshes for Fusion.

Runs outside Fusion (needs mujoco, numpy, trimesh):  python cad/yam.py
Writes build/yam_L.stl, build/yam_R.stl (repo frame, mm) and build/yam_poses.json (flange frames, repo mm) that
cad/model.py reads to hang the tools. The YAM gripper is replaced by the station's quick-change tools: the tool
axis is the 'gripper' body's +z (joint 6), its origin the flange face.
"""
import json
import os

import mujoco
import numpy as np
import trimesh

import params as P
import station_kin as K

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(REPO, 'assets', 'yam', 'yam.xml')
BUILD = os.path.join(REPO, 'build')


def posed(q, T_mount):
    """Meshes of base..link5 and the flange frame for joint angles q, with the YAM base at T_mount (4x4, mm)."""
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    d.qpos[:len(q)] = q
    mujoco.mj_forward(m, d)
    parts = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        R = d.geom_xmat[g].reshape(3, 3)
        w = (v @ R.T + d.geom_xpos[g]) * 1000.0                      # base frame, mm
        w = w @ T_mount[:3, :3].T + T_mount[:3, 3]
        parts.append(trimesh.Trimesh(w, f, process=False))
    gid = m.body('gripper').id
    Rg = T_mount[:3, :3] @ d.xmat[gid].reshape(3, 3)
    pg = T_mount[:3, :3] @ (d.xpos[gid] * 1000.0) + T_mount[:3, 3]
    return trimesh.util.concatenate(parts), dict(pos=pg.tolist(), R=Rg.tolist())


def main():
    os.makedirs(BUILD, exist_ok=True)
    out = {}
    for side, pose in K.poses().items():
        T = K.yam_mount(side, pose)
        mesh, flange = posed(pose['q'], T)
        path = os.path.join(BUILD, 'yam_%s.stl' % side)
        mesh.export(path)
        out[side] = dict(flange=flange, mount=T.tolist(), stl=path, faces=len(mesh.faces))
        print(side, 'flange at', np.round(flange['pos'], 1), 'tool axis', np.round(np.array(flange['R'])[:, 2], 2))
    with open(os.path.join(BUILD, 'yam_poses.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
