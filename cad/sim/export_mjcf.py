"""MuJoCo scene of the station from cad/model.py: car proxy + portal frame as static geoms, and per side the big
arm (X carriage slide, mast Z slide, boom yaw hinge, boom slide) carrying the i2rt YAM (attached from
assets/yam/yam.xml) with a tool on its flange and a 'tip_<side>' site at the tool's working point.

    python cad/sim/export_mjcf.py            -> cad/sim/station.xml (+ meshes from assets/yam)

Collision filtering: car geoms contype 1 / conaffinity 2, arm geoms (the safety shell, incl. the tool shaft)
contype 2 / conaffinity 1, so only arm-vs-car contacts are generated. The frame does not collide (the carriage
runs on it by design). The tool's working end is group 3 and does not collide: it touches what it cleans.
"""
import math
import os
import sys

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import model as M  # noqa: E402
import params as P  # noqa: E402
import station_kin as K  # noqa: E402

REPO = M.REPO
YAM_XML = os.path.join(REPO, 'assets', 'yam', 'yam.xml')
OUT = os.path.join(HERE, 'station.xml')
mm = 0.001

# working point of each tool along the flange z axis (mm), and its contact patch half size
TOOL_TIP = {'vac_crevice': 200, 'vac_brush': 95, 'mop_wet': 80, 'wipe_dry': 80, 'vac_pipe': 150, 'vac_wide': 100}
# working end shown on the tool (radius, half height) in m: nozzle lip, brush head, pads
TOOL_END = {'vac_crevice': (0.012, 0.02), 'vac_brush': (0.055, 0.015), 'mop_wet': (0.075, 0.012),
            'wipe_dry': (0.065, 0.012), 'vac_pipe': (0.0127, 0.005), 'vac_wide': (0.030, 0.008)}
# tool shaft radius (m): the 1-inch vacuum pipe is 25.4 mm across; the older tools sit on a 48 mm shaft
TOOL_R = {'vac_crevice': 0.024, 'vac_brush': 0.024, 'mop_wet': 0.024, 'wipe_dry': 0.024, 'vac_pipe': 0.0127, 'vac_wide': 0.0127}

RGBA = {'car paint': (0.6, 0.1, 0.1, 1), 'glass': (0.6, 0.8, 0.9, 0.3), 'seat': (0.35, 0.35, 0.38, 1),
        'carpet': (0.17, 0.17, 0.18, 1), 'mat': (0.08, 0.08, 0.08, 1), 'dash': (0.16, 0.16, 0.16, 1),
        'headliner': (0.8, 0.78, 0.74, 1), 'steel blue': (0.14, 0.31, 0.55, 1)}


def add_static(body, piece, i, collide=True):
    rgba = RGBA.get(piece.look, (0.7, 0.7, 0.7, 1))
    for j, s in enumerate(piece.shapes):
        name = '%s_%d_%d' % (piece.name.replace(' ', '_'), i, j)
        if s[0] == 'box':
            _, c, (ax, ay), size = s
            g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[v * mm for v in c],
                              size=[v * mm / 2 for v in size], rgba=rgba)
            g.alt.xyaxes = list(ax) + list(ay)
        elif s[0] == 'cyl':
            _, a, b, r0, r1 = s
            g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE if r0 != r1 else mujoco.mjtGeom.mjGEOM_CYLINDER,
                              fromto=[v * mm for v in list(a) + list(b)], size=[max(r0, r1) * mm, 0, 0], rgba=rgba)
        else:
            continue
        g.contype, g.conaffinity, g.group = (1, 2, 0) if collide else (0, 0, 2)


def add_scan(spec, body, name):
    """The aligned scan (cad/scan.py) as textured visual meshes, group 0, no contacts: the safety shell against the
    scan is the point-cloud check in scanshell.py, which is exact for an open, noisy scan surface."""
    import json
    d = os.path.join(REPO, 'assets', 'scans', name, 'aligned')
    meta = json.load(open(os.path.join(REPO, 'assets', 'scans', name, 'params.json'), encoding='utf-8'))
    for part in meta['parts']:
        stem = os.path.splitext(part['mesh'])[0]
        idx = stem.rsplit('_', 1)[1]
        png = os.path.join(d, 'material_%s_material.png' % idx)
        spec.add_mesh(name='scan_' + stem, file=os.path.join(d, part['mesh']))
        mat = None
        if os.path.exists(png):
            tex = spec.add_texture(name='tex_' + stem, type=mujoco.mjtTexture.mjTEXTURE_2D, file=png)
            mat = spec.add_material(name='mat_' + stem)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'tex_' + stem
        g = body.add_geom(name='scan_' + stem, type=mujoco.mjtGeom.mjGEOM_MESH, meshname='scan_' + stem)
        if mat is not None:
            g.material = 'mat_' + stem
        g.contype, g.conaffinity, g.group = 0, 0, 0


def quat_xy(x, y):
    """Quaternion of the frame with axes x, y (z = x cross y). Frames ignore alt.xyaxes on attach (LESSONS.md)."""
    import numpy as np
    x, y = np.array(x, float), np.array(y, float)
    R = np.column_stack([x, y, np.cross(x, y)])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q.tolist()


def arm_geom(body, **kw):
    g = body.add_geom(**kw)
    g.contype, g.conaffinity, g.group = 2, 1, 1
    return g


def build(poses=None):
    poses = poses or P.POSE
    spec = mujoco.MjSpec()
    spec.modelname = 'car_interior_station'
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1000
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    fl = wb.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], rgba=[0.85, 0.85, 0.85, 1])
    fl.contype, fl.conaffinity = 1, 2

    m = M.Model()
    if P.CAR_SOURCE == 'proxy':
        M.car(m)
    M.frame(m)
    car_b = wb.add_body(name='car')
    frame_b = wb.add_body(name='frame')
    for i, p in enumerate(m.pieces):
        # only the car (and the floor) count for the safety shell; the carriage runs on the frame by design
        car = p.group.startswith('01')
        add_static(car_b if car else frame_b, p, i, collide=car)
    if P.CAR_SOURCE.startswith('scan:'):
        add_scan(spec, car_b, P.CAR_SOURCE.split(':', 1)[1])

    A, F = P.ARM, P.FRAME
    for side, s in K.SIDES.items():
        pose = poses[side]
        car_z = F['beam_z'] - 190
        cb = wb.add_body(name='carriage_%s' % side, pos=[0, s * A['rail_y'] * mm, 0])
        cb.add_joint(name='x_%s' % side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                     range=[-(F['post_x'] - 250) * mm, (F['post_x'] - 250) * mm])
        for _, _, shp in K.carriage_shapes(side, 0.0):          # carriage body frame: x = 0, y = rail_y
            ry0 = s * A['rail_y']
            if shp[0] == 'box':
                c, size = shp[1], shp[3]
                arm_geom(cb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c[0] * mm, (c[1] - ry0) * mm, c[2] * mm],
                         size=[v * mm / 2 for v in size])
            else:
                a, b = shp[1], shp[2]
                arm_geom(cb, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                         fromto=[a[0] * mm, (a[1] - ry0) * mm, a[2] * mm, b[0] * mm, (b[1] - ry0) * mm, b[2] * mm],
                         size=[shp[3] * mm, 0, 0])
        # mast: slide joint value = foot height above the floor (m)
        mb = cb.add_body(name='mast_%s' % side)
        mb.add_joint(name='z_%s' % side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                     range=[A['mast_z_min'] * mm, A['mast_z_max'] * mm])
        # Z column: one stage from the foot up, sliding through the carriage's bearing block (gantry Z axis)
        ms, cl = A['mast'] * mm / 2, A['column_len'] * mm
        arm_geom(mb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, cl / 2], size=[ms, ms, cl / 2])
        yb = mb.add_body(name='yaw_%s' % side)
        yb.add_joint(name='yaw_%s' % side, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, s],
                     range=[math.radians(v) for v in A['yaw_range']])
        arm_geom(yb, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -0.055], size=[0.085, 0.055, 0])
        bz = (K.boom_axis_z(dict(z=0)) - 0) * mm               # boom axis relative to the mast foot
        bs = A['boom'] * mm / 2
        # yaw head: the boom bearing housing on the yaw axis; the telescopic boom's outer stage starts here
        arm_geom(yb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, bz], size=[bs + 0.02, 0.18, bs + 0.02])
        sb = yb.add_body(name='boom_%s' % side)
        sb.add_joint(name='boom_%s' % side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -s, 0],
                     range=[A['boom_min'] * mm, A['boom_max'] * mm])
        # telescopic boom: N nested stages of length Ls. Stage k's front end sits at qmin + (q - qmin) k / (N - 1):
        # stage 0 is fixed on the yaw head, stage N-1 is the tip (this body), stages 1..N-2 ride mimic slide joints
        # 'boomstage<k>_<side>' (set by the planner's robot backend from the boom joint). Nothing sticks out behind.
        N, Ls = A.get('boom_stages', 6), A.get('boom_stage_len', 450) * mm
        qmin = A['boom_min'] * mm
        half = lambda k: bs + 0.008 * (N - 1 - k)                 # outer stages slightly larger
        arm_geom(sb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, s * (Ls / 2 - 0.05), bz], size=[half(N - 1), Ls / 2, half(N - 1)])
        arm_geom(yb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, -s * qmin + s * (Ls / 2 - 0.05), bz], size=[half(0), Ls / 2, half(0)])
        for k in range(1, N - 1):
            st_b = yb.add_body(name='boomstage%d_%s' % (k, side), pos=[0, -s * qmin, 0])
            st_b.add_joint(name='boomstage%d_%s' % (k, side), type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -s, 0],
                           range=[0, (A['boom_max'] - A['boom_min']) * mm])
            arm_geom(st_b, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, s * (Ls / 2 - 0.05), bz], size=[half(k), Ls / 2, half(k)])
        mount_z = bz - bs
        arm_geom(sb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, mount_z - K.MOUNT_PLATE / 2 * mm],
                 size=[0.07, 0.09, K.MOUNT_PLATE / 2 * mm])
        # YAM hung upside down, zero-pose reach along the boom: Rz(psi0) Rx(180), psi0 = atan2(-s, 0)
        if A['wrist_pitch'] and A['yam_mount'] == 'end':
            # pitch joint at the boom end, axis horizontal and across the boom; the YAM sits on its far face
            wb_ = sb.add_body(name='wrist_%s' % side, pos=[0, -s * K.END_OFFSET * mm, bz])
            wb_.add_joint(name='pitch_%s' % side, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0],
                          range=[math.radians(v) for v in A['wrist_pitch']])
            arm_geom(wb_, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[-0.06, 0, 0, 0.06, 0, 0], size=[0.055, 0, 0])
            fr = wb_.add_frame(pos=[0, -s * 0.07, 0], quat=quat_xy([0, 0, -1], [s, 0, 0]))
        elif A['yam_mount'] == 'end' and A.get('slides'):
            # boom-end slides: a vertical drop plate hangs from the boom end; its carriage carries a short cross
            # slide (along the boom frame's x, i.e. across the boom); the YAM sits on the cross slide's end face
            dm = A['drop_max'] * mm
            db = sb.add_body(name='drop_%s' % side, pos=[0, -s * K.END_OFFSET * mm, bz])
            db.add_joint(name='drop_%s' % side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, -1], range=[0, dm])
            # two-stage drop telescope: a guide hanging 0.18 m from the boom end and a 0.18 m stage riding with
            # the slide (pokes above the boom only while nearly retracted, and at most 0.18 m)
            st = dm / 2 + 0.005
            arm_geom(sb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, -s * (K.END_OFFSET * mm - 0.035), bz - st / 2],
                     size=[0.06, 0.035, st / 2 + bs / 2])                  # outer stage on the boom end
            arm_geom(db, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, st / 2], size=[0.045, 0.025, st / 2])  # inner
            arm_geom(db, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, -s * 0.02, 0.05, 0, -s * 0.02, -0.05],
                     size=[0.045, 0, 0])                                   # drop actuator block
            lo_, hi_ = A['shift_range']
            # compact cross slide (telescopic): a 0.15 m guide on the drop carriage, a 0.15 m stage on the slide
            arm_geom(db, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, -s * 0.045, 0], size=[0.075, 0.015, 0.035])
            hb = db.add_body(name='shift_%s' % side)
            hb.add_joint(name='shift_%s' % side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                         range=[lo_ * mm, hi_ * mm])
            arm_geom(hb, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, -s * 0.07, 0], size=[0.075, 0.012, 0.03])  # stage
            arm_geom(hb, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, -s * 0.06, 0, 0, -s * 0.09, 0],
                     size=[0.05, 0, 0])                                    # shift actuator / YAM adapter
            if A.get('tilt'):
                # wrist tilt: hinge across the boom; positive turns the YAM base from along the boom to down
                tb = hb.add_body(name='tilt_%s' % side, pos=[0, -s * 0.12, 0])
                tb.add_joint(name='tilt_%s' % side, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[s, 0, 0],
                             range=[math.radians(v) for v in A['tilt']])
                arm_geom(tb, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[-0.05, 0, 0, 0.05, 0, 0],
                         size=[0.05, 0, 0])                                # tilt actuator
                fr = tb.add_frame(pos=[0, -s * 0.06, 0], quat=quat_xy([0, 0, -1], [s, 0, 0]))
            else:
                fr = hb.add_frame(pos=[0, -s * 0.09, 0], quat=quat_xy([0, 0, -1], [s, 0, 0]))
        elif A['yam_mount'] == 'end':
            # base z along the boom (0, -s, 0), base x down: y = z x x
            fr = sb.add_frame(pos=[0, -s * K.END_OFFSET * mm, bz], quat=quat_xy([0, 0, -1], [s, 0, 0]))
        else:
            psi = math.atan2(-s, 0)
            c, sn = math.cos(psi), math.sin(psi)
            fr = sb.add_frame(pos=[0, 0, mount_z - K.MOUNT_PLATE * mm], quat=quat_xy([c, sn, 0], [sn, -c, 0]))
        yam = mujoco.MjSpec.from_file(YAM_XML)               # attach consumes the child spec
        fr.attach_body(yam.body('base'), '%s_' % side, '')
        grip = spec.body('%s_gripper' % side)
        tool = pose['tool']
        tl = TOOL_TIP[tool] * mm
        # tool shaft: part of the safety shell, stops reach.TOOL_FREE short of the tip (reach.Arm.set_tool resizes
        # it per tool); the working end (nozzle lip, pad) is visual only and may touch the surface being cleaned
        free = 0.010 if tool.startswith('vac_') else 0.06  # a vacuum pipe's body runs to its mouth
        half = max(0.005, (tl - free) / 2)
        g = grip.add_geom(name='shaft_%s' % side, type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=[0, 0, half],
                          size=[TOOL_R[tool], half, 0], rgba=[0.2, 0.4, 0.9, 1])
        g.contype, g.conaffinity, g.group = 2, 1, 1
        er, eh = TOOL_END[tool]                          # working end of this tool (pipe mouth rim, brush head, pad)
        g = grip.add_geom(name='pad_%s' % side, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, tl - eh],
                          size=[er, eh, 0], rgba=[0.9, 0.7, 0.2, 1])
        g.contype, g.conaffinity, g.group = 0, 0, 3
        grip.add_site(name='tip_%s' % side, pos=[0, 0, tl], size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 1])
    for gm in spec.geoms:
        if gm.type == mujoco.mjtGeom.mjGEOM_MESH and not gm.name.startswith('scan_'):
            gm.contype, gm.conaffinity, gm.group = 2, 1, 1
    for mesh in spec.meshes:
        if not mesh.name.startswith('scan_'):
            mesh.file = os.path.join(REPO, 'assets', 'yam', 'assets', os.path.basename(mesh.file))
    return spec


def main():
    spec = build()
    model = spec.compile()
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write(spec.to_xml())
    print(OUT, 'nq', model.nq, 'ngeom', model.ngeom,
          'joints', [model.joint(i).name for i in range(model.njnt)])


if __name__ == '__main__':
    main()
