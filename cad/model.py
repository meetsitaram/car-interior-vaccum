"""Pure-Python model of the station (mm, repo frame; see params.py). Fusion (cad/fusion/station.py) and later the
MuJoCo export read this; edit the model here, not in Fusion.

Every piece is a list of primitive shapes (unioned) minus cuts:
  ('box', centre, (ax, ay), (sx, sy, sz))   oriented box: ax, ay unit axes (az = ax x ay), full sizes
  ('cyl', a, b, r0, r1)                     cylinder / cone from end centre a to b
  ('sphere', c, r)
Mesh pieces (the posed YAMs) carry `stl` instead of shapes.
"""
import json
import math
import os

import params as P
import station_kin as K

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


class Piece:
    def __init__(self, group, name, look, shapes=(), cuts=(), stl=None, mat=None):
        self.group, self.name, self.look, self.mat = group, name, look, mat
        self.shapes, self.cuts, self.stl = list(shapes), list(cuts), stl


def box(c, size, ax=X, ay=Y):
    return ('box', list(c), (tuple(ax), tuple(ay)), tuple(size))


def box_span(x0, x1, y0, y1, z0, z1):
    return box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))


def cyl(a, b, r, r1=None):
    return ('cyl', list(a), list(b), r, r if r1 is None else r1)


def rz(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def ry(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


def add(a, b): return [a[i] + b[i] for i in range(3)]
def mul(a, k): return [a[i] * k for i in range(3)]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class Model:
    def __init__(self):
        self.pieces = []

    def add(self, *a, **k):
        p = Piece(*a, **k)
        self.pieces.append(p)
        return p


# ================================================================ car proxy

def car(m):
    C = P.CAR
    hw = C['width'] / 2
    L2 = C['length'] / 2
    fz, sill, belt, top, roof = C['floor_z'], C['sill_z'], C['belt_z'], C['open_top_z'], C['roof_z']
    ax_, bx, cx = C['a_x'], C['b_x'], C['c_x']
    g = '01 Car'

    # wheels
    for sx in (1, -1):
        for sy in (1, -1):
            xc, yc = sx * C['wheelbase'] / 2, sy * (C['track'] / 2)
            m.add(g + '/wheels', 'tyre %s%s' % ('F' if sx > 0 else 'R', 'L' if sy > 0 else 'R'), 'tyre',
                  [cyl((xc, yc - C['tyre_w'] / 2, C['tyre_r']), (xc, yc + C['tyre_w'] / 2, C['tyre_r']), C['tyre_r'])])

    # lower body: floor pan, rockers, front (engine bay + hood), rear (trunk)
    body = g + '/body'
    m.add(body, 'floor pan', 'carpet', [box_span(cx - 350, ax_ + 100, -hw + 80, hw - 80, C['ground'] + 60, fz)])
    for s in (1, -1):
        m.add(body, 'rocker %s' % ('L' if s > 0 else 'R'), 'car paint',
              [box_span(cx - 350, ax_ + 50, s * (hw - 90), s * hw, C['ground'], sill)])
    m.add(body, 'front end', 'car paint', [box_span(ax_ + 50, L2, -hw, hw, C['ground'] + 100, 880)])
    m.add(body, 'hood', 'car paint', [box(((ax_ + 100 + L2) / 2, 0, 880), (L2 - ax_ - 100, C['width'] - 40, 30),
                                      ax=ry(X, 6))])
    m.add(body, 'rear end', 'car paint', [box_span(-L2, cx - 300, -hw, hw, C['ground'] + 120, belt + 40)])
    m.add(body, 'firewall', 'car paint', [box_span(ax_ + 30, ax_ + 80, -hw + 80, hw - 80, fz, 880)])
    m.add(body, 'toe board', 'carpet', [box(((ax_ + 650) / 2 + 100, 0, fz + 120), (420, C['width'] - 200, 30),
                                            ax=ry(X, -35))])
    m.add(body, 'rear seat pan', 'carpet', [box_span(cx - 300, cx + 420, -hw + 90, hw - 90, fz, fz + 70)])

    # greenhouse: pillars, roof, glass
    gh = g + '/greenhouse'
    for s in (1, -1):
        side = 'L' if s > 0 else 'R'
        yy = s * (hw - 60)
        # A pillar: from cowl (ax_+50, belt) raked back to roof front (ax_-450, roof)
        a0, a1 = (ax_ + 120, yy, belt - 60), (ax_ - 420, yy * 0.93, top + 60)
        m.add(gh, 'A pillar ' + side, 'car paint', [cyl(a0, a1, 45)])
        m.add(gh, 'B pillar ' + side, 'car paint', [box_span(bx - 60, bx + 60, yy - 40, yy + 40, sill, top + 80)])
        m.add(gh, 'C pillar ' + side, 'car paint', [cyl((cx - 380, yy, belt + 20), (cx + 120, yy * 0.93, top + 60), 70)])
        m.add(gh, 'roof rail ' + side, 'car paint', [box_span(cx + 80, ax_ - 420, yy * 0.93 - 50, yy * 0.93 + 50,
                                                          top, top + 90)])
        m.add(gh, 'sill trim ' + side, 'black plastic', [box_span(cx, ax_, s * (hw - 160), s * (hw - 80), fz,
                                                                  sill + 20)])
    m.add(gh, 'roof', 'car paint', [box_span(cx + 80, ax_ - 420, -hw * 0.93, hw * 0.93, top + 90, roof)])
    m.add(gh, 'headliner', 'headliner', [box_span(cx + 100, ax_ - 440, -hw * 0.9, hw * 0.9, top + 40, top + 90)])
    ws_len = math.hypot(540, top + 60 - belt + 60)
    ws_ang = math.degrees(math.atan2(top + 60 - (belt - 60), 540))
    m.add(gh, 'windshield', 'glass', [box((ax_ - 150, 0, (belt - 60 + top + 60) / 2), (ws_len, C['width'] - 160, 6),
                                          ax=ry(X, -ws_ang))])
    m.add(gh, 'rear glass', 'glass', [box((cx - 130, 0, (belt + 20 + top + 60) / 2), (ws_len * 0.9, C['width'] - 220, 6),
                                          ax=ry(X, ws_ang - 8))])

    # interior: dash, console, seats, wheel, package shelf
    it = g + '/interior'
    m.add(it, 'dashboard', 'dash', [box_span(ax_ - 330, ax_ + 40, -hw + 90, hw - 90, 620, 900),
                                    box_span(ax_ - 430, ax_ - 300, -hw + 120, hw - 120, 760, 880)])
    m.add(it, 'centre stack', 'dash', [box_span(ax_ - 520, ax_ - 300, -130, 130, fz + 100, 760)])
    m.add(it, 'centre console', 'dash', [box_span(bx - 260, ax_ - 500, -110, 110, fz, fz + 330)])
    drv = 1 if C['lhd'] else -1
    sw_c = (ax_ - 520, drv * 370, 860)
    sw_ax = ry(X, -62)
    m.add(it, 'steering wheel', 'black plastic',
          [cyl(add(sw_c, mul(sw_ax, -15)), add(sw_c, mul(sw_ax, 15)), 190)],
          cuts=[cyl(add(sw_c, mul(sw_ax, -20)), add(sw_c, mul(sw_ax, 20)), 165)])
    m.add(it, 'steering hub', 'black plastic', [cyl(sw_c, (ax_ - 250, drv * 370, 800), 70, 45),
                                                box(sw_c, (40, 330, 20), ax=sw_ax)])
    for s in (1, -1):
        side = 'L' if s > 0 else 'R'
        yc = s * 380
        # front seat: cushion top at 560, back raked 22 deg
        m.add(it, 'front seat ' + side, 'seat',
              [box_span(-330, 250, yc - 260, yc + 260, fz + 80, 560),
               box((-370, yc, 900), (130, 500, 680), ax=ry(X, -22)),
               box((-470, yc, 1300), (110, 260, 200), ax=ry(X, -22)),
               box_span(-250, 180, yc - 180, yc + 180, fz, fz + 80)])
    m.add(it, 'rear bench', 'seat',
          [box_span(cx + 40, cx + 560, -hw + 160, hw - 160, fz + 70, 590),
           box((cx - 10, 0, 910), (130, C['width'] - 340, 640), ax=ry(X, -25))])
    m.add(it, 'rear headrests', 'seat', [box((cx - 110, s * 400, 1270), (100, 250, 190), ax=ry(X, -25))
                                         for s in (1, -1)])
    m.add(it, 'package shelf', 'dash', [box_span(cx - 450, cx - 120, -hw + 120, hw - 120, belt + 30, belt + 50)])
    for s in (1, -1):
        side = 'L' if s > 0 else 'R'
        m.add(it, 'front mat ' + side, 'mat', [box_span(ax_ - 600, ax_ - 120, s * 120, s * 650, fz, fz + 12)])
        m.add(it, 'rear mat ' + side, 'mat', [box_span(cx + 560, bx - 380, s * 120, s * 650, fz, fz + 12)])

    # doors, opened about vertical front hinges
    dr = g + '/doors'
    t = C['door_t']
    for s in (1, -1):
        side = 'L' if s > 0 else 'R'
        for name, x_front, x_back in (('front', ax_ - 20, bx + 70), ('rear', bx - 70, cx - 60)):
            ln = x_front - x_back
            hinge = (x_front, s * hw, 0)
            ang = -s * C['door_open_deg']                 # rear edge swings outwards
            ux = rz((-1, 0, 0), ang)                      # along the door, hinge -> rear edge
            uy = rz((0, s, 0), ang)                       # outwards normal
            def at(u, v, z):
                return add(hinge, add(mul(ux, u), add(mul(uy, v), [0, 0, z])))
            lower_h = belt - sill + 60
            m.add(dr, '%s door %s' % (name, side), 'car paint',
                  [box(at(ln / 2, -t / 2, sill - 30 + lower_h / 2), (ln, t, lower_h), ax=ux, ay=uy),
                   box(at(ln / 2, -t / 2 + 15, belt + 30 + (top - belt) / 2), (ln - 60, 30, top - belt - 40),
                       ax=ux, ay=uy)],
                  cuts=[box(at(ln / 2, -t / 2 + 15, belt + 30 + (top - belt) / 2), (ln - 160, 40, top - belt - 140),
                            ax=ux, ay=uy)])
            m.add(dr, '%s door card %s' % (name, side), 'dash',
                  [box(at(ln / 2, -t - 10, sill + lower_h / 2), (ln - 80, 20, lower_h - 80), ax=ux, ay=uy)])
            m.add(dr, '%s window %s' % (name, side), 'glass',
                  [box(at(ln / 2, -t / 2 + 15, belt + 30 + (top - belt) / 2), (ln - 160, 5, top - belt - 140),
                       ax=ux, ay=uy)])


# ================================================================ portal frame

def frame(m):
    F = P.FRAME
    g = '02 Frame'
    px, py, bz, tb = F['post_x'], F['post_y'], F['beam_z'], F['tube']
    for sx in (1, -1):
        for sy in (1, -1):
            nm = 'post %s%s' % ('F' if sx > 0 else 'R', 'L' if sy > 0 else 'R')
            c = (sx * px, sy * py)
            m.add(g + '/posts', nm, 'steel blue',
                  [box_span(c[0] - tb / 2, c[0] + tb / 2, c[1] - tb / 2, c[1] + tb / 2, 0, bz + tb)])
            m.add(g + '/posts', nm + ' base plate', 'galvanized',
                  [box_span(c[0] - 150, c[0] + 150, c[1] - 150, c[1] + 150, 0, 15)])
            # knee braces post -> beam
            m.add(g + '/posts', nm + ' knee brace', 'steel blue',
                  [cyl((c[0], c[1] - sy * tb / 2 * 0, bz - 500), (c[0] - sx * 500, c[1], bz - 10), 30)])
    for sy in (1, -1):
        side = 'L' if sy > 0 else 'R'
        m.add(g + '/beams', 'side beam ' + side, 'steel blue',
              [box_span(-px - tb / 2, px + tb / 2, sy * py - tb / 2, sy * py + tb / 2, bz, bz + tb)])
        # rail directly under the side beam; the carriage cantilevers the Z column inboard to rail_y
        m.add(g + '/rails', 'rail beam ' + side, 'aluminium',
              [box_span(-px, px, sy * py - 100, sy * py + 100, bz - 80, bz)])
        for dy in (-60, 60):
            m.add(g + '/rails', 'linear guide %s %+d' % (side, dy), 'galvanized',
                  [box_span(-px, px, sy * py + dy - 12.5, sy * py + dy + 12.5, bz - 103, bz - 80)])
        m.add(g + '/rails', 'rack ' + side, 'galvanized',
              [box_span(-px, px, sy * py - 14, sy * py + 14, bz - 110, bz - 80)])
        # cable carrier tray on the outboard side of the beam
        m.add(g + '/rails', 'cable tray ' + side, 'black plastic',
              [box_span(-px, 0, sy * (py + 70), sy * (py + 200), bz + 20, bz + 40)])
    # no cross beams (they crossed the camera views): each side is a self-supporting track on its corner posts
    # (optional intermediate posts via FRAME['mid_post_x']; off by default: the boom tail sweeps outboard). Intermediate posts
    # stand outboard of the rail (clear of the carriage) and hold the beam with a bracket; every post gets an
    # outboard diagonal strut to a ground plate for lateral stiffness.
    off, out = F.get('mid_post_offset', 300), F.get('strut_out', 450)
    for sy in (1, -1):
        side = 'L' if sy > 0 else 'R'
        for x in F.get('mid_post_x', ()):
            yp = sy * (py + off)
            nm = 'mid post %s %+d' % (side, x)
            m.add(g + '/posts', nm, 'steel blue',
                  [box_span(x - tb / 2, x + tb / 2, yp - tb / 2, yp + tb / 2, 0, bz + tb)])
            m.add(g + '/posts', nm + ' base plate', 'galvanized', [box_span(x - 150, x + 150, yp - 150, yp + 150, 0, 15)])
            m.add(g + '/posts', nm + ' beam bracket', 'steel blue',
                  [box_span(x - 60, x + 60, min(sy * py, yp), max(sy * py, yp), bz, bz + tb)])
        for x in [-px, px] + list(F.get('mid_post_x', ())):
            yp = sy * (py + (0 if abs(x) == px else off))
            yf = yp + sy * out
            # low brace, below the boom's lowest height (the boom tail sweeps outboard at 0.6-2.0 m)
            m.add(g + '/posts', 'strut %s %+d' % (side, x), 'steel blue', [cyl((x, yp, F.get('strut_top', 400)), (x, yf, 40), 35)])
            m.add(g + '/posts', 'strut %s %+d foot' % (side, x), 'galvanized',
                  [box_span(x - 120, x + 120, yf - 120, yf + 120, 0, 15)])


# ================================================================ big arms, YAMs, tools

def tool_shapes(tool, o, ez, ex):
    """Primitive shapes of a tool whose quick-change face is at o, pointing along ez (unit), ex across."""
    ey = cross(ez, ex)
    at = lambda u, v, w: add(o, add(mul(ex, u), add(mul(ey, v), mul(ez, w))))
    qc = [cyl(o, at(0, 0, P.QC_T), P.QC_D / 2)]
    # lengths match export_mjcf.TOOL_TIP: crevice 200, brush 95, mop 80, wipe 80 mm from the flange face
    if tool == 'vac_crevice':
        return qc + [cyl(at(0, 0, P.QC_T), at(0, 0, 60), 24),
                     cyl(at(0, 0, 60), at(0, 0, 200), 18, 9),
                     cyl(at(0, 0, 40), at(0, -40, 40), 16)], 'black plastic'
    if tool == 'vac_brush':
        return qc + [cyl(at(0, 0, P.QC_T), at(0, 0, 45), 22),
                     box(at(0, 0, 62), (130, 40, 34), ax=ex, ay=ey),
                     box(at(0, 0, 87), (120, 30, 16), ax=ex, ay=ey)], 'grey plastic'
    if tool == 'mop_wet':
        return qc + [cyl(at(0, 0, P.QC_T), at(0, 0, 40), 20),
                     box(at(0, 0, 52), (160, 100, 24), ax=ex, ay=ey),
                     box(at(0, 0, 72), (175, 115, 16), ax=ex, ay=ey)], 'mop blue'
    if tool == 'wipe_dry':
        return qc + [cyl(at(0, 0, P.QC_T), at(0, 0, 40), 20),
                     box(at(0, 0, 52), (130, 85, 24), ax=ex, ay=ey),
                     box(at(0, 0, 72), (140, 95, 16), ax=ex, ay=ey)], 'wipe yellow'
    raise KeyError(tool)


def arms(m, poses_json=None):
    A, F = P.ARM, P.FRAME
    bz = F['beam_z']
    poses_json = poses_json or os.path.join(REPO, 'build', 'yam_poses.json')
    yp = json.load(open(poses_json, encoding='utf-8')) if os.path.exists(poses_json) else {}
    poses = K.poses()
    for side, s in K.SIDES.items():
        pose = poses[side]
        g = '03 Arm %s' % side
        x, ry_ = pose['x'], s * A['rail_y']
        car_z = A['carriage_z']                            # carriage plate underside
        for nm, look, shp in K.carriage_shapes(side, x):
            m.add(g + '/carriage', nm, look, [shp])
        ms = A['mast']
        foot = K.mast_foot(side, pose)
        m.add(g + '/mast', 'Z column', 'aluminium',
              [box_span(x - ms / 2, x + ms / 2, ry_ - ms / 2, ry_ + ms / 2, foot[2], foot[2] + A['column_len'])])
        # yaw joint at the mast foot
        m.add(g + '/boom', 'yaw drive', 'black plastic',
              [cyl((x, ry_, foot[2]), (x, ry_, foot[2] - 110), 85)])
        d = K.boom_dir(side, pose['yaw'])
        bzax = K.boom_axis_z(pose)
        perp = (-d[1], d[0], 0)
        b0 = (x, ry_, bzax)
        L = pose['boom']
        bs = A['boom']
        m.add(g + '/boom', 'boom outer', 'aluminium',
              [box(add(b0, mul(d, 200)), (640, bs, bs), ax=d, ay=perp)])
        tip = add(b0, mul(d, L))
        m.add(g + '/boom', 'boom inner', 'aluminium dark',
              [box(add(tip, mul(d, -200)), (500, bs - 20, bs - 20), ax=d, ay=perp)])
        if A['yam_mount'] == 'end':
            m.add(g + '/boom', 'YAM mount plate', 'aluminium',
                  [box(add(tip, mul(d, K.END_OFFSET - K.MOUNT_PLATE / 2)), (K.MOUNT_PLATE, 140, 180), ax=d, ay=perp)])
        else:
            m.add(g + '/boom', 'YAM mount plate', 'aluminium',
                  [box(add(tip, [0, 0, -bs / 2 - K.MOUNT_PLATE / 2]), (180, 140, K.MOUNT_PLATE), ax=d, ay=perp)])
        m.add(g + '/boom', 'vacuum hose', 'hose',
              [cyl(add(b0, [0, 0, bs / 2 + 25]), add(tip, [0, 0, bs / 2 + 25]), 25),
               cyl((x, ry_ + s * (ms / 2 + 30), car_z - 60), (x, ry_ + s * (ms / 2 + 30), foot[2]), 25)])
        if side in yp:
            m.add(g + '/YAM', 'YAM %s (buy)' % side, 'yam', stl=yp[side]['stl'])
            fl = yp[side]['flange']
            R = fl['R']
            ez = (R[0][2], R[1][2], R[2][2])
            ex = (R[0][0], R[1][0], R[2][0])
            shapes, look = tool_shapes(pose['tool'], fl['pos'], ez, ex)
            m.add(g + '/tool', P.TOOLS[pose['tool']]['label'], look, shapes)
        tool_rack(m, side, pose['tool'])


def tool_rack(m, side, on_arm):
    """Four-slot tool dock per side on the front post, at boom height: the arm parks at the front end, yaws
    outwards and drops each tool into a fork. The tools not on the arm sit here."""
    F = P.FRAME
    s = K.SIDES[side]
    px, py = F['post_x'] - 260, s * (P.ARM['rail_y'] - 0)
    g = '04 Tool dock %s' % side
    z0 = 900
    m.add(g + '/stand', 'dock stand', 'steel blue',
          [box_span(px - 40, px + 40, py - 40, py + 40, 0, z0),
           box_span(px - 250, px + 250, py - 250, py + 250, 0, 12)])
    m.add(g + '/stand', 'dock shelf', 'aluminium',
          [box_span(px - 60, px + 60, py - 330, py + 330, z0, z0 + 20)])
    ys = [-240, -80, 80, 240]
    for tool, dy in zip(P.TOOL_ORDER, ys):
        o = (px, py + dy, z0 + 20 + 330 if tool == 'vac_crevice' else z0 + 20 + 160)
        fz_ = o[2] - P.QC_T
        m.add(g + '/forks', 'fork ' + tool, 'galvanized',
              [box_span(px - 50, px + 50, py + dy - 45, py + dy + 45, fz_ - 10, fz_),
               box_span(px + 50, px + 70, py + dy - 20, py + dy + 20, z0 + 20, fz_)],
              cuts=[box_span(px - 60, px + 10, py + dy - 26, py + dy + 26, fz_ - 20, fz_ + 10)])
        if tool == on_arm:
            continue
        shapes, look = tool_shapes(tool, (o[0], o[1], o[2] - 0), (0, 0, -1), (0, 1, 0))
        m.add(g + '/tools', P.TOOLS[tool]['label'], look, shapes)
    # shop vac and the wet-towel bucket/wringer next to the dock
    m.add(g + '/utility', 'shop vac', 'vac red',
          [cyl((px + 300, py, 0), (px + 300, py, 550), 200),
           cyl((px + 300, py, 550), (px + 300, py, 680), 160, 120)])
    m.add(g + '/utility', 'towel wetting tank', 'mop blue',
          [box_span(px - 500, px - 300, py - 150, py + 150, 0, 650)])


STAGES = [('car', car), ('frame', frame), ('arms', arms)]


def build_all():
    m = Model()
    for _, f in STAGES:
        f(m)
    return m


if __name__ == '__main__':
    m = build_all()
    from collections import Counter
    print(len(m.pieces), Counter(p.group.split('/')[0] for p in m.pieces))
