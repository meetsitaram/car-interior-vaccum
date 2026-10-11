"""Big-arm kinematics (pure Python, also imported inside Fusion). Repo frame, mm.

Per side (s = +1 left, -1 right) the big arm is: X carriage on the overhead rail -> vertical mast (foot height z)
-> boom yaw about Z at the mast foot -> telescoping horizontal boom (length = yaw axis to YAM base) -> YAM hung
upside down under the boom tip, its zero-pose reach direction along the boom.
"""
import math

import params as P

SIDES = {'L': 1, 'R': -1}


def boom_dir(side, yaw_deg):
    """Unit boom direction: straight into the car at yaw 0, + yaw turns towards the nose (+X)."""
    s, a = SIDES[side], math.radians(yaw_deg)
    return [math.sin(a), -s * math.cos(a), 0.0]


def mast_foot(side, pose):
    return [pose['x'], SIDES[side] * P.ARM['rail_y'], pose['z']]


def boom_axis_z(pose):
    """Boom centreline: below the yaw drive (mast foot - half mast - 60 mm)."""
    return pose['z'] - P.ARM['mast'] / 2 - 60


MOUNT_PLATE = 16                      # YAM adapter plate thickness (mm)
END_OFFSET = 60                       # 'end' mount: boom end face beyond the tip point (mm)


def carriage_shapes(side, x):
    """(name, look, shape) of the carriage at rail position x: plate from the rail (under the side beam) to the
    Z column, bearing block around the column, drive motors. Repo frame, mm."""
    A, F = P.ARM, P.FRAME
    s, ry, py, cz = SIDES[side], SIDES[side] * A['rail_y'], SIDES[side] * F['post_y'], A['carriage_z']
    ylo, yhi = min(ry, py) - 140, max(ry, py) + 130

    def box(x0, x1, y0, y1, z0, z1):
        return ('box', [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], ((1, 0, 0), (0, 1, 0)),
                (x1 - x0, y1 - y0, z1 - z0))

    def cyl(a, b, r):
        return ('cyl', list(a), list(b), r, r)

    bl = A['bearing_len']
    return [('carriage plate', 'aluminium', box(x - 220, x + 220, ylo, yhi, cz, cz + 25)),
            ('Z bearing block', 'aluminium dark', box(x - 130, x + 130, ry - 130, ry + 130, cz - bl, cz)),
            ('X drive motor', 'black plastic', cyl((x + 150, py, cz), (x + 150, py, cz - 180), 45)),
            ('Z drive motor', 'black plastic', cyl((x - 200, ry + s * 40, cz), (x - 200, ry + s * 40, cz - 220), 45))]


def boom_tip(side, pose):
    f, d = mast_foot(side, pose), boom_dir(side, pose['yaw'])
    return [f[0] + d[0] * pose['boom'], f[1] + d[1] * pose['boom'], boom_axis_z(pose)]


def yam_mount(side, pose):
    """4x4 transform (numpy if available, else nested lists) of the YAM base.
    'hang': under the boom tip, upside down, base +x along the boom. 'end': on the boom's end face, base +z along
    the boom, base +x down."""
    d = boom_dir(side, pose['yaw'])
    t = boom_tip(side, pose)
    if P.ARM['yam_mount'] == 'end':
        down = [0.0, 0.0, -1.0]
        y = [d[1] * down[2] - d[2] * down[1], d[2] * down[0] - d[0] * down[2], d[0] * down[1] - d[1] * down[0]]
        R = [[down[0], y[0], d[0]], [down[1], y[1], d[1]], [down[2], y[2], d[2]]]
        t = [t[0] + d[0] * END_OFFSET, t[1] + d[1] * END_OFFSET, t[2]]
    else:
        psi = math.atan2(d[1], d[0])
        c, s = math.cos(psi), math.sin(psi)
        R = [[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]]      # Rz(psi) @ Rx(180)
        t = [t[0], t[1], t[2] - P.ARM['boom'] / 2 - MOUNT_PLATE]
    try:
        import numpy as np
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        return T
    except ImportError:
        return [R[0] + [t[0]], R[1] + [t[1]], R[2] + [t[2]], [0, 0, 0, 1]]


def pose_from_q(q, tool):
    """Big-arm + YAM joint vector (sim order: x, z, yaw, boom in m / rad, then the 6 YAM joints) -> POSE entry."""
    return dict(x=q[0] * 1000, z=q[1] * 1000, yaw=math.degrees(q[2]), boom=q[3] * 1000, q=list(q[4:10]), tool=tool)


def poses():
    """The poses shown in CAD: build/showcase.json (picked from the reach study) if present, else params.POSE."""
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'build', 'showcase.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    return P.POSE
