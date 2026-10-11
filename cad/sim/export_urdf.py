"""The station as one articulated robot for Isaac Sim: isaac/station/station.urdf (+ meshes/).

Built from the compiled MuJoCo model (export_mjcf.build), so joints, limits and geometry match the reach and
coverage studies exactly. Tree: world (fixed: portal frame visuals) -> per side carriage (prismatic x) -> mast
(prismatic z) -> yaw (revolute) -> boom (prismatic) -> [pitch] -> YAM base -> link1..link5 -> gripper (revolute
joints 1-6) -> tool. Joint names are the MuJoCo ones (x_L, z_L, yaw_L, boom_L, L_joint1 ... R_joint6), so plans
from coverage_scan.py / reach.py replay by name. Visual = collision geometry (primitives and YAM STLs); the car is
not part of the robot.

    python cad/sim/export_urdf.py
"""
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402

OUT = os.path.join(EX.REPO, 'isaac', 'station')
JTYPE = {mujoco.mjtJoint.mjJNT_SLIDE: 'prismatic', mujoco.mjtJoint.mjJNT_HINGE: 'revolute'}
COLOR = {'frame': (0.14, 0.31, 0.55, 1), 'arm': (0.84, 0.84, 0.86, 1), 'yam': (0.92, 0.92, 0.93, 1),
         'tool': (0.24, 0.43, 0.9, 1)}


def rpy(R):
    """URDF fixed-axis roll-pitch-yaw of a rotation matrix (R = Rz(y) Ry(p) Rx(r))."""
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-8:
        r, y = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        r, y = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return r, p, y


def origin(el, pos, R):
    ET.SubElement(el, 'origin', xyz='%.6g %.6g %.6g' % tuple(pos), rpy='%.6g %.6g %.6g' % rpy(R))


def quat_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def geom_element(m, g, link, mesh_dir, role):
    t, size = m.geom_type[g], m.geom_size[g]
    pos, R = m.geom_pos[g], quat_mat(m.geom_quat[g])
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        name = m.mesh(mid).name
        dst = os.path.join(mesh_dir, name + '.stl')
        if not os.path.exists(dst):
            import trimesh
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            trimesh.Trimesh(v, f, process=False).export(dst)       # compiled mesh frame = geom frame
        shape = ('mesh', dict(filename='meshes/%s.stl' % name))
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        shape = ('box', dict(size='%.6g %.6g %.6g' % tuple(2 * size)))
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        shape = ('cylinder', dict(radius='%.6g' % size[0], length='%.6g' % (2 * size[1])))
    else:
        return
    for tag in ('visual', 'collision'):
        el = ET.SubElement(link, tag)
        origin(el, pos, R)
        geo = ET.SubElement(el, 'geometry')
        ET.SubElement(geo, shape[0], **shape[1])
        if tag == 'visual':
            mat = ET.SubElement(el, 'material', name=role)
            ET.SubElement(mat, 'color', rgba='%.3g %.3g %.3g %.3g' % COLOR[role])


def main():
    m = EX.build().compile()
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    mesh_dir = os.path.join(OUT, 'meshes')
    os.makedirs(mesh_dir)
    robot = ET.Element('robot', name='car_interior_station')
    ET.SubElement(robot, 'link', name='world')
    # portal frame: static visuals on a fixed link
    frame = ET.SubElement(robot, 'link', name='portal_frame')
    j = ET.SubElement(robot, 'joint', name='frame_fixed', type='fixed')
    ET.SubElement(j, 'parent', link='world')
    ET.SubElement(j, 'child', link='portal_frame')
    for g in range(m.ngeom):
        if m.geom_group[g] == 2 and m.geom_bodyid[g] == m.body('frame').id:
            geom_element(m, g, frame, mesh_dir, 'frame')
    names = {}
    for b in range(1, m.nbody):
        bname = m.body(b).name
        if not (bname.endswith('_L') or bname.endswith('_R') or bname.startswith(('L_', 'R_'))):
            continue
        names[b] = bname
        link = ET.SubElement(robot, 'link', name=bname)
        mass = max(float(m.body_mass[b]), 0.05)
        inert = ET.SubElement(link, 'inertial')
        origin(inert, m.body_ipos[b], quat_mat(m.body_iquat[b]))
        ET.SubElement(inert, 'mass', value='%.6g' % mass)
        I = np.maximum(m.body_inertia[b], 1e-5)
        ET.SubElement(inert, 'inertia', ixx='%.6g' % I[0], iyy='%.6g' % I[1], izz='%.6g' % I[2],
                      ixy='0', ixz='0', iyz='0')
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_group[g] == 3:
                continue
            role = 'tool' if m.geom(g).name.startswith('shaft') else \
                'yam' if bname.startswith(('L_', 'R_')) else 'arm'
            geom_element(m, g, link, mesh_dir, role)
        parent = m.body_parentid[b]
        pname = names.get(parent, 'world')
        jids = [i for i in range(m.njnt) if m.jnt_bodyid[i] == b]
        jt = ET.SubElement(robot, 'joint', name=m.joint(jids[0]).name if jids else bname + '_fixed',
                           type=JTYPE[m.jnt_type[jids[0]]] if jids else 'fixed')
        ET.SubElement(jt, 'parent', link=pname)
        ET.SubElement(jt, 'child', link=bname)
        origin(jt, m.body_pos[b], quat_mat(m.body_quat[b]))
        if jids:
            i = jids[0]
            if np.linalg.norm(m.jnt_pos[i]) > 1e-9:
                raise ValueError('joint %s has an offset anchor; URDF needs it at the body origin' % m.joint(i).name)
            ET.SubElement(jt, 'axis', xyz='%.6g %.6g %.6g' % tuple(m.jnt_axis[i]))
            lo, hi = m.jnt_range[i]
            prism = m.jnt_type[i] == mujoco.mjtJoint.mjJNT_SLIDE
            ET.SubElement(jt, 'limit', lower='%.6g' % lo, upper='%.6g' % hi,
                          effort='2000' if prism else '60', velocity='0.5' if prism else '3.0')
    tree = ET.ElementTree(robot)
    ET.indent(tree, '  ')
    path = os.path.join(OUT, 'station.urdf')
    tree.write(path, encoding='utf-8', xml_declaration=True)
    joints = [j.get('name') for j in robot.iter('joint') if j.get('type') != 'fixed']
    print(path, len(list(robot.iter('link'))), 'links,', len(joints), 'moving joints:', joints)


if __name__ == '__main__':
    main()
