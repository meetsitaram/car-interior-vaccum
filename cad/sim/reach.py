"""Reach solver with a safety shell: can an arm put its tool on a cabin point, pressing along the surface normal,
while every arm part keeps CLEAR from the car?

The safety shell: every arm geom (carriage, mast, yaw drive, boom stages, YAM link hulls, tool shaft) must stay
>= CLEAR (30 mm) from every car geom. Only the tool's working end (the last TOOL_FREE mm: nozzle lip, pad) may
touch, and only the surface being cleaned. A point counts as reached when:
  1. the tip is within POS_TOL and the tool axis within AXIS_TOL of -normal,
  2. the shell is clear in that pose, and
  3. the shell is also clear in the approach pose APPROACH mm back along the normal (the tool comes in straight).

IK: damped least squares on the arm's 10 joints, with contact rows that push shell geoms away whenever they come
within CLEAR + PUSH of the car, and a null-space bias keeping the mast high.

    python cad/sim/reach.py                  -> hand-picked surfaces (TARGETS); cad/sim/coverage.py samples all
"""
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402
import params as P  # noqa: E402

C = P.CAR
POS_TOL = 0.015          # m
AXIS_TOL = math.radians(35)
# how far the tool axis may tilt from the surface normal: a crevice nozzle works at a slant, pads must lie flat
TOOL_TOL = {'vac_crevice': math.radians(60), 'vac_brush': math.radians(35), 'mop_wet': math.radians(25),
            'wipe_dry': math.radians(25), 'vac_pipe': math.radians(15),
            'vac_wide': math.radians(15)}
CLEAR = 0.030            # m: safety shell, arm parts to car surface, never less
PUSH = 0.020             # m: contacts start pushing at CLEAR + PUSH
APPROACH = 0.100         # m: the approach pose stands this far back along the normal
TOOL_FREE = 0.060        # m: working end of the tool that may touch
SEEDS = 10
hw = C['width'] / 2

# surface name -> (centre mm, u axis, v axis, half sizes (u, v) mm, outward normal, tool)
fz = C['floor_z']
TARGETS = {
    'front floor L': ((C['a_x'] - 360, 385, fz + 15), (1, 0, 0), (0, 1, 0), (200, 230), (0, 0, 1), 'vac_crevice'),
    'front floor R': ((C['a_x'] - 360, -385, fz + 15), (1, 0, 0), (0, 1, 0), (200, 230), (0, 0, 1), 'vac_crevice'),
    'rear floor L': ((-560, 385, fz + 15), (1, 0, 0), (0, 1, 0), (150, 230), (0, 0, 1), 'vac_crevice'),
    'rear floor R': ((-560, -385, fz + 15), (1, 0, 0), (0, 1, 0), (150, 230), (0, 0, 1), 'vac_crevice'),
    'front seat L cushion': ((-40, 380, 565), (1, 0, 0), (0, 1, 0), (250, 220), (0, 0, 1), 'vac_brush'),
    'front seat R cushion': ((-40, -380, 565), (1, 0, 0), (0, 1, 0), (250, 220), (0, 0, 1), 'vac_brush'),
    'rear bench cushion': ((C['c_x'] + 300, 0, 595), (1, 0, 0), (0, 1, 0), (230, 680), (0, 0, 1), 'vac_brush'),
    'dashboard top': ((C['a_x'] - 200, 0, 905), (1, 0, 0), (0, 1, 0), (110, 700), (0, 0, 1), 'wipe_dry'),
    'headliner': ((-250, 0, C['open_top_z'] + 35), (1, 0, 0), (0, 1, 0), (650, 700), (0, 0, -1), 'wipe_dry'),
}
GRID = 110


def target_points():
    out = []
    for name, (c, u, v, (hu, hv), n, tool) in TARGETS.items():
        u, v, n, c = np.array(u, float), np.array(v, float), np.array(n, float), np.array(c, float)
        nu, nv = max(1, int(2 * hu // GRID) + 1), max(1, int(2 * hv // GRID) + 1)
        for a in np.linspace(-hu, hu, nu):
            for b in np.linspace(-hv, hv, nv):
                out.append(dict(surface=name, p=((c + a * u + b * v) / 1000).tolist(),
                                n=(n / np.linalg.norm(n)).tolist(), tool=tool))
    return out


class Arm:
    def __init__(self, model, side):
        self.m, self.side = model, side
        names = ['x_%s', 'z_%s', 'yaw_%s', 'boom_%s'] + (['pitch_%s'] if P.ARM['wrist_pitch'] else []) + \
            (['drop_%s', 'shift_%s'] if P.ARM.get('slides') else []) + (['tilt_%s'] if P.ARM.get('tilt') else [])
        names = [n % side for n in names] + ['%s_joint%d' % (side, i) for i in range(1, 7)]
        self.n = len(names)
        self.tol = AXIS_TOL
        self.scan = None                                  # scanshell.ScanShell when the car is a scan
        self.jid = [model.joint(n).id for n in names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jid])
        self.lo = np.array([model.jnt_range[j][0] for j in self.jid])
        self.hi = np.array([model.jnt_range[j][1] for j in self.jid])
        self.site = model.site('tip_%s' % side).id
        self.shaft = model.geom('shaft_%s' % side).id
        self.pad = model.geom('pad_%s' % side).id
        self.bodies = {b for b in range(model.nbody)
                       if model.body(b).name.endswith('_' + side) or model.body(b).name.startswith(side + '_')}

    def set_tool(self, tool):
        """Move the tip site, resize the shaft (it stops TOOL_FREE short of the tip) and the working end for
        this tool."""
        m, tl = self.m, EX.TOOL_TIP[tool] / 1000
        self.tol = TOOL_TOL[tool]
        m.site_pos[self.site] = [0, 0, tl]
        half = max(0.005, (tl - (0.010 if tool.startswith('vac_') else TOOL_FREE)) / 2)   # pipe body runs to its rim
        m.geom_pos[self.shaft] = [0, 0, half]
        m.geom_size[self.shaft][0] = EX.TOOL_R[tool]
        m.geom_size[self.shaft][1] = half
        m.geom_rbound[self.shaft] = half + m.geom_size[self.shaft][0]
        r, h = EX.TOOL_END[tool]                          # working end: visual only, may touch the surface
        m.geom_size[self.pad][:2] = [r, h]
        m.geom_pos[self.pad] = [0, 0, tl - h]
        m.geom_rbound[self.pad] = (r * r + h * h) ** 0.5
        if self.scan is not None:
            self.scan.resize_shaft(m, self)

    def seed(self, rng, p, n=None):
        """Half the seeds are geometric: pick a YAM base point 0.25-0.45 m off the target along the normal (plus
        jitter), then solve the big arm (x, mast, yaw, boom) to put the base there. The rest are random."""
        q = rng.uniform(self.lo, self.hi)
        q[0] = np.clip(p[0] + rng.uniform(-0.6, 0.6), self.lo[0], self.hi[0])
        q[1] = rng.uniform(max(self.lo[1], 0.85), self.hi[1] - 0.1)
        q[2] = rng.uniform(-0.8, 0.8)
        q[3] = rng.uniform(0.4, 1.1)
        if n is None or rng.random() < 0.4:
            return q
        import station_kin as K
        s = K.SIDES[self.side]
        drop = 0.0
        if P.ARM.get('slides'):
            k = 4 + (1 if P.ARM['wrist_pitch'] else 0)
            drop = q[k] = rng.uniform(0, P.ARM['drop_max'] / 1000)
            q[k + 1] = rng.uniform(-0.1, 0.1)
        for _ in range(20):
            b = np.asarray(p) + np.asarray(n) * rng.uniform(0.25, 0.45) + rng.normal(0, 0.08, 3)
            z = b[2] + drop - K.boom_axis_z(dict(z=0)) / 1000
            a = rng.uniform(self.lo[2], self.hi[2])
            reach_y = (s * P.ARM['rail_y'] / 1000 - b[1]) / (s * math.cos(a))   # yaw axis -> base along the boom
            boom = reach_y - K.END_OFFSET / 1000
            x = b[0] - reach_y * math.sin(a)
            cand = np.array([x, z, a, boom])
            if np.all(cand >= self.lo[:4]) and np.all(cand <= self.hi[:4]):
                q[:4] = cand
                return q
        return q

def setup(model):
    """Shell geoms report contacts out to CLEAR + PUSH."""
    for g in range(model.ngeom):
        if model.geom_contype[g] == 2:
            model.geom_margin[g] = CLEAR + PUSH


def shell_contacts(model, data, arm):
    """(min distance arm-to-car in m, [(world point on the arm, arm body, push direction, distance)]) for
    everything within CLEAR + PUSH: MuJoCo contacts (proxy car, floor) plus the scan point cloud if loaded."""
    out, dmin = [], 1.0
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if (b1 in arm.bodies) == (b2 in arm.bodies):
            continue
        dmin = min(dmin, c.dist)
        body, sgn = (b1, -1.0) if b1 in arm.bodies else (b2, 1.0)  # frame normal points from geom1 to geom2
        out.append((c.pos.copy(), body, sgn * c.frame[:3].copy(), c.dist))
    if arm.scan is not None:
        ds, cs = arm.scan.contacts(model, data, arm, CLEAR + PUSH)
        dmin = min(dmin, ds)
        out += cs
    return dmin, out


def ik(model, data, arm, p, n, q0, iters=250):
    """Returns (q, pos_err m, axis_err rad, min shell distance m)."""
    q = q0.copy()
    jp, jr, jc = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros((3, model.nv))
    target_axis = -np.asarray(n)
    lam = 0.03
    want = CLEAR + PUSH
    for _ in range(iters):
        data.qpos[arm.qadr] = q
        mujoco.mj_fwdPosition(model, data)
        x = data.site_xpos[arm.site]
        z = data.site_xmat[arm.site].reshape(3, 3)[:, 2]
        ep = np.asarray(p) - x
        ea = np.cross(z, target_axis)
        dmin, cons = shell_contacts(model, data, arm)
        if (dmin >= CLEAR and np.linalg.norm(ep) < POS_TOL * 0.5
                and math.acos(np.clip(z @ target_axis, -1, 1)) < arm.tol * 0.5):
            break
        rows, errs = [], []
        for pos, body, push, dist in cons:
            if dist >= want:
                continue
            mujoco.mj_jac(model, data, jc, None, pos, body)
            rows.append(push @ jc[:, arm.dadr])
            errs.append(want - dist)
        mujoco.mj_jacSite(model, data, jp, jr, arm.site)
        J = np.vstack([jp[:, arm.dadr], 0.3 * jr[:, arm.dadr]] + [3.0 * r for r in rows])
        # locked joints (lo == hi, e.g. the outer arm held at a station) must not take a share of the step:
        # damped least squares would spend most of each correction on them and the clip would throw it away
        J[:, (arm.hi - arm.lo) < 1e-9] = 0.0
        e = np.concatenate([ep, 0.3 * ea, 3.0 * np.array(errs)])
        Jinv = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(J.shape[0]))
        dq = Jinv @ e
        bias = np.zeros(arm.n)
        bias[1] = 0.05 * (arm.hi[1] - q[1])
        dq += (np.eye(arm.n) - Jinv @ J) @ bias
        q = np.clip(q + np.clip(dq, -0.12, 0.12), arm.lo, arm.hi)
    return q, *evaluate(model, data, arm, q, p, n)


def evaluate(model, data, arm, q, p, n):
    data.qpos[arm.qadr] = q
    mujoco.mj_fwdPosition(model, data)
    x = data.site_xpos[arm.site]
    z = data.site_xmat[arm.site].reshape(3, 3)[:, 2]
    dmin, _ = shell_contacts(model, data, arm)
    return (float(np.linalg.norm(np.asarray(p) - x)), float(math.acos(np.clip(z @ -np.asarray(n), -1, 1))),
            float(dmin))


def park(model, data, arms):
    """Both arms out of the way (mast up, boom in, at the ends of the rails) before solving for one."""
    for a in arms.values():
        q = np.clip(np.zeros(a.n), a.lo, a.hi)
        q[0] = a.lo[0] if a.side == 'R' else a.hi[0]
        q[1], q[3] = a.hi[1], a.lo[3]
        data.qpos[a.qadr] = q


def contact_point(arms, p, n):
    """Tool target on the real surface (scan + splat) when the car is a scan; p itself for the proxy car."""
    arm = next(iter(arms.values()))
    if arm.scan is None:
        return np.asarray(p, float)
    # the pad must clear every point under its footprint (fuzzy fabric in the scan): sit STANDOFF above the
    # highest points under the whole pad, ignoring the top 0.5 % as floaters
    return arm.scan.snap(p, n, radius=float(arm.m.geom_size[arm.pad][0]), pct=99.5)


def solve(model, data, arms, t, rng, seeds=SEEDS):
    """Best result for target t over both arms (nearer arm first)."""
    p, n = np.asarray(t['p']), np.asarray(t['n'])
    p = contact_point(arms, p, n)
    order = sorted(arms.values(), key=lambda a: abs(p[1] - (0.5 if a.side == 'L' else -0.5)))
    best = None

    def score(r):
        return (r['ok'], r['clear'] >= CLEAR, -r['pos_err'])

    for arm in order:
        park(model, data, arms)
        arm.set_tool(t['tool'])
        for _ in range(seeds):
            q, ep, ea, dmin = ik(model, data, arm, p, n, arm.seed(rng, p, n))
            r = dict(ok=False, side=arm.side, q=q.tolist(), pos_err=ep, axis_err=ea, clear=dmin, approach=None,
                     p_contact=p.tolist())
            if ep <= POS_TOL and ea <= arm.tol and dmin >= CLEAR:
                qa, epa, eaa, da = ik(model, data, arm, p + n * APPROACH, n, q, iters=120)
                r['approach'] = dict(q=qa.tolist(), pos_err=epa, clear=da)
                r['ok'] = epa <= POS_TOL * 2 and da >= CLEAR
            if best is None or score(r) > score(best):
                best = r
            if best['ok']:
                return best
    return best


def why(r):
    if r['ok']:
        return 'ok'
    if r['pos_err'] > POS_TOL or r['axis_err'] > TOOL_TOL.get(r.get('tool'), AXIS_TOL):
        return 'out of reach'
    if r['clear'] < CLEAR:
        return 'shell too close'
    return 'approach blocked'


def load(poses=None):
    model = EX.build(poses).compile()
    setup(model)
    data = mujoco.MjData(model)
    arms = {s: Arm(model, s) for s in ('L', 'R')}
    if P.CAR_SOURCE.startswith('scan:'):
        import scanshell
        shell = scanshell.ScanShell(model, P.CAR_SOURCE.split(':', 1)[1], arms, clear=CLEAR)
        for a in arms.values():
            a.scan = shell
    return model, data, arms


def main():
    rng = np.random.default_rng(0)
    model, data, arms = load()
    res = [dict(t, **solve(model, data, arms, t, rng)) for t in target_points()]
    by = {}
    for r in res:
        d = by.setdefault(r['surface'], [0, 0])
        d[0] += r['ok']
        d[1] += 1
    tot = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
    print('reached %d / %d targets (%.0f %%), shell %d mm, approach %d mm' % (
        tot[0], tot[1], 100 * tot[0] / tot[1], CLEAR * 1000, APPROACH * 1000))
    for k, (ok, n) in by.items():
        print('  %-22s %3d / %3d' % (k, ok, n))
    with open(os.path.join(EX.REPO, 'build', 'reach_%s.json' % P.ARM['yam_mount']), 'w', encoding='utf-8') as fh:
        json.dump(res, fh)
    return res


if __name__ == '__main__':
    main()
