"""Robot interface for the planner (docs/CLEANING_PLAN.md section 4) and today's MuJoCo backend.

A robot is a JSON config (clean/robots/<name>.json): carrier joints (place the manipulator base), manipulator
joints (move the tool), tool frame, posture limits, rest posture. The planner only uses this interface:

    q (np.ndarray over carrier + manip joints), robot.lo / robot.hi, robot.carrier / robot.manip (index arrays)
    robot.set(q); robot.tool_pose() -> (p, axis); robot.base_pose() -> (p, R)
    robot.spheres() -> (centres, radii, is_tip); robot.clearance(space) -> (min link margin, min tip margin, per sphere)
    robot.jac_tool() -> (Jp, Jaxis) over q; robot.jac_point(body, p) -> Jp over q

Collision spheres: every collision geom of the robot is sampled and the samples grouped into clusters of about
sphere_cluster; each cluster becomes a sphere containing all its samples (conservative). Spheres on the last
tip_length of the tool are 'tip' spheres (allowed down to the tip margin).

    python -m clean.robot           -> checks the backend against reach.Arm at the saved rav41 pose
"""
import json
import os
import sys

import mujoco
import numpy as np

from clean.config import CONFIG, REPO

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(name):
    return json.load(open(os.path.join(HERE, 'robots', name + '.json')))


class Robot:
    """Base class: everything the planner may use. Backends fill the abstract parts."""

    def __init__(self, cfg, side):
        self.cfg, self.side = cfg, side
        sub = lambda v: v.replace('{s}', side) if isinstance(v, str) else v
        self.carrier_names = [sub(n) for n in cfg['carrier_joints']]
        self.manip_names = [sub(n) for n in cfg['manip_joints']]
        self.names = self.carrier_names + self.manip_names
        self.carrier = np.arange(len(self.carrier_names))
        self.manip = np.arange(len(self.carrier_names), len(self.names))
        self.posture = {sub(k): v for k, v in cfg.get('posture_limits', {}).items()}
        self.rest = {sub(k): v for k, v in cfg.get('rest', {}).items()}

    def posture_bounds(self):
        lo, hi = self.lo.copy(), self.hi.copy()
        for k, (a, b) in self.posture.items():
            i = self.names.index(k)
            lo[i], hi[i] = max(lo[i], a), min(hi[i], b)
        return lo, hi

    def rest_q(self, q_carrier):
        q = np.zeros(len(self.names))
        q[self.carrier] = q_carrier
        for k, v in self.rest.items():
            q[self.names.index(k)] = v
        return np.clip(q, self.lo, self.hi)

    def _resolve(self, k, v):
        i = self.names.index(k.replace('{s}', self.side))
        if isinstance(v, str) and v[:2] in ('lo', 'hi'):         # 'lo', 'hi', 'lo+0.55', 'hi-0.55'
            base = self.lo[i] if v.startswith('lo') else self.hi[i]
            return i, base + (float(v[2:]) if len(v) > 2 else 0.0)
        return i, float(v)

    def park_q(self):
        """Parked: carrier from the config's park pose, manipulator folded."""
        q = self.rest_q(np.clip(np.zeros(len(self.carrier)), self.lo[self.carrier], self.hi[self.carrier]))
        for k, v in self.cfg.get('park', {}).get(self.side, {}).items():
            i, val = self._resolve(k, v)
            q[i] = val
        return np.clip(q, self.lo, self.hi)

    def entry_waypoints(self, q_goal):
        """[(label, q)] from park to q_goal (manipulator folded) following the config's entry sequence."""
        q = self.park_q()
        out = []
        for step in self.cfg.get('entry_sequence', []):
            q = q.copy()
            for k, v in step.get('set', {}).items():
                i, val = self._resolve(k, v)
                q[i] = val
            for k in step.get('goal', []):
                i = self.names.index(k.replace('{s}', self.side))
                q[i] = q_goal[i]
            out.append((step['label'], q))
        q = q.copy()
        q[self.carrier] = q_goal[self.carrier]
        out.append(('in place', q))
        return out

    def clearance(self, space):
        c, r, tip = self.spheres()
        d = space.clearance(c) - r
        link = d[~tip].min() if (~tip).any() else 1.0
        tipm = d[tip].min() if tip.any() else 1.0
        return link, tipm, d


class MujocoStation(Robot):
    """The station (cad/sim/export_mjcf.py) for one side, as a planner robot."""

    def __init__(self, cfg, side, model=None, data=None):
        super().__init__(cfg, side)
        sys.path.insert(0, os.path.join(REPO, 'cad'))
        sys.path.insert(0, os.path.join(REPO, 'cad', 'sim'))
        if model is None:
            from clean.config import register_sim_tool
            tool = register_sim_tool()                       # the planner's tool preset (CLEAN_TOOL), not the JSON
            import export_mjcf as EX
            import params as P
            poses = {s: dict(P.POSE[s], tool=tool) for s in P.POSE}
            model = EX.build(poses).compile()
            data = mujoco.MjData(model)
        self.m, self.d = model, data
        jid = [model.joint(n).id for n in self.names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.lo = np.array([model.jnt_range[j][0] for j in jid])
        self.hi = np.array([model.jnt_range[j][1] for j in jid])
        self.site = model.site(cfg['tool_frame'].replace('{s}', side)).id
        # mimic joints (telescopic boom stages): (qpos address, index of the driving joint, factor, driver's lower limit)
        self.mimic = []
        for jn, mc in cfg.get('mimic', {}).items():
            jn = jn.replace('{s}', side)
            try:
                jm = model.joint(jn).id
            except KeyError:
                continue
            i = self.names.index(mc['of'].replace('{s}', side))
            self.mimic.append((int(model.jnt_qposadr[jm]), i, float(mc['k']), float(self.lo[i])))
        self.base_body = model.body(cfg['manip_base_body'].replace('{s}', side)).id
        root = model.body('carriage_%s' % side).id
        self.bodies = {b for b in range(model.nbody) if self._under(b, root)}
        self._make_spheres()

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def _make_spheres(self):
        """Clusters of surface samples per collision geom (shell geoms, tool shaft and mouth) -> spheres."""
        import scanshell
        m, step = self.m, self.cfg['sphere_cluster']
        tl = self.m.site_pos[self.site][2]
        shaft = m.geom('shaft_%s' % self.side).id
        pad = m.geom('pad_%s' % self.side).id
        geoms, local, radii, tip = [], [], [], []
        # the pipe: exact spheres along its axis (radius = pipe radius + 1 mm, every 8 mm), the lowest touching the
        # mouth plane; the ones within tip_length of the mouth are tip spheres
        rp = m.geom_size[shaft][0] + 0.001
        zc = np.arange(tl - rp, 0.0, -0.008)
        for zb in zc:
            geoms.append(shaft)
            local.append(np.array([0.0, 0.0, zb - m.geom_pos[shaft][2]]))
            radii.append(rp)
            tip.append(zb + rp > tl - self.cfg['tip_length'] - 0.008)
        # a mouth wider than the pipe (flared nozzle): a ring of small tip spheres around its rim
        mr = m.geom_size[pad][0]
        if mr > rp + 0.003:
            rs = 0.008
            for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                geoms.append(pad)
                local.append(np.array([(mr - rs) * np.cos(a), (mr - rs) * np.sin(a), m.geom_size[pad][1] - rs]))
                radii.append(rs)
                tip.append(True)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in self.bodies or g in (shaft, pad):
                continue
            if m.geom_contype[g] != 2:
                continue
            pts = scanshell.geom_points(m, g, 0.008)
            if not len(pts):
                continue
            # coarser spheres on the big carrier parts (boom, column, slides); fine ones on the manipulator and tool
            on_manip = self._under(m.geom_bodyid[g], self.base_body)
            cl = step if on_manip else self.cfg.get('carrier_sphere_cluster', step)
            key = np.floor(pts / cl).astype(int)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            for k in range(inv.max() + 1):
                q = pts[inv.ravel() == k]
                c = q.mean(0)
                geoms.append(g)
                local.append(c)
                radii.append(np.linalg.norm(q - c, axis=1).max() + 0.002)
                # tip spheres: on the tool, within tip_length of the working point (the pipe mouth)
                if g in (shaft, pad):
                    zg = m.geom_pos[g][2] + c[2]                  # tool geoms sit on the flange axis
                    tip.append(zg > tl - self.cfg['tip_length'] - radii[-1])
                else:
                    tip.append(False)
        self.sg, self.sl = np.array(geoms), np.array(local)
        self.sr, self.stip = np.array(radii), np.array(tip)

    # ---- state
    def set(self, q):
        self.d.qpos[self.qadr] = q
        for adr, i, k, lo in self.mimic:
            self.d.qpos[adr] = (q[i] - lo) * k
        mujoco.mj_kinematics(self.m, self.d)

    def full_qpos(self, q):
        """(addresses, values) for q plus its mimic joints: for exporters that write qpos directly."""
        adr = list(self.qadr) + [a for a, _, _, _ in self.mimic]
        val = list(q) + [(q[i] - lo) * k for _, i, k, lo in self.mimic]
        return np.array(adr), np.array(val)

    def get(self):
        return self.d.qpos[self.qadr].copy()

    def tool_pose(self):
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return self.d.site_xpos[self.site].copy(), R @ np.array(self.cfg['tool_axis'], float)

    def base_pose(self):
        return self.d.xpos[self.base_body].copy(), self.d.xmat[self.base_body].reshape(3, 3).copy()

    def spheres(self):
        R = self.d.geom_xmat[self.sg].reshape(-1, 3, 3)
        c = np.einsum('nij,nj->ni', R, self.sl) + self.d.geom_xpos[self.sg]
        return c, self.sr, self.stip

    # ---- Jacobians over q (carrier + manip)
    def jac_tool(self):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        _, axis = self.tool_pose()
        return jp[:, self.dadr], np.cross(jr[:, self.dadr].T, axis).T        # d(axis)/dq = w x axis

    def jac_point(self, body, p):
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, None, np.asarray(p, float), int(body))
        return jp[:, self.dadr]

    def sphere_bodies(self):
        return self.m.geom_bodyid[self.sg]


def load(name='station_yam', side='R', model=None, data=None):
    cfg = load_config(name)
    if cfg['backend'] == 'mujoco_station':
        return MujocoStation(cfg, side, model, data)
    raise ValueError('unknown backend ' + cfg['backend'])


def _check():
    """M4 check: same tip as reach.Arm at the saved rav41 pose; sphere count; clearance against the M1 space."""
    from clean import scene
    rob = load()                                    # puts cad/ and cad/sim/ on sys.path
    import reach as R
    st = json.load(open(os.path.join(REPO, 'build', 'rav41_station.json')))
    q = np.array(st['q_R'])
    rob.set(q)
    p, a = rob.tool_pose()
    arm = R.Arm(rob.m, 'R')
    arm.set_tool('vac_pipe')
    rob.d.qpos[arm.qadr] = q
    mujoco.mj_kinematics(rob.m, rob.d)
    p2 = rob.d.site_xpos[arm.site]
    print('tool tip  %s  vs reach.Arm %s  (diff %.3f mm)' % (np.round(p, 4), np.round(p2, 4), 1000 * np.linalg.norm(p - p2)))
    c, r, tip = rob.spheres()
    print('spheres: %d (%d tip), radius %.0f-%.0f mm' % (len(r), tip.sum(), 1000 * r.min(), 1000 * r.max()))
    sp = scene.load()
    link, tipm, d = rob.clearance(sp)
    worst = rob.m.body(rob.sphere_bodies()[np.argmin(np.where(tip, 1, d))]).name
    print('clearance at the saved pose: links %.1f mm (closest: %s), pipe mouth %.1f mm' % (link * 1000, worst, tipm * 1000))
    import time
    t = time.perf_counter()
    for _ in range(50):
        rob.set(q)
        rob.clearance(sp)
    print('FK + clearance check per state: %.2f ms' % ((time.perf_counter() - t) / 50 * 1000))


if __name__ == '__main__':
    _check()
