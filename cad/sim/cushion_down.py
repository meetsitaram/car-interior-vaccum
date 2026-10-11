"""Cushion cleaning with the YAM hanging over the seat (the user's layout):

  enter with the YAM folded and in line with the boom (tilt 0), then the wrist tilt turns the YAM base to face
  straight down 22-34 cm above the cushion; the outer arm (rail, column, yaw, boom, drop, shift, tilt) then stays
  fixed and the YAM alone sweeps the cushion below it.

    python cad/sim/cushion_down.py              -> station candidates and YAM-only coverage of the 55 waypoints

1. Folded posture: the YAM joint vector with the smallest radius around its base (build/yam_folded.json).
2. Station: damped least squares on the 7 outer axes so the YAM base body sits at (cushion centre + h * normal +
   lateral offset) with its axis along -normal, YAM folded, every part >= reach.CLEAR from the car.
3. Coverage: for each station, every sweep waypoint is checked in parallel: can the YAM alone (outer axes locked)
   put the brush flat on it with the shell and pad rules?
"""
import json
import multiprocessing as mp
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import coverage_path as CP  # noqa: E402
import cushion as CU  # noqa: E402
import cushion_sweep as CS  # noqa: E402
import export_mjcf as EX  # noqa: E402
import reach as R  # noqa: E402
import scanshell  # noqa: E402

NB = 7                   # outer axes: x, z, yaw, boom, drop, shift, tilt
FOLDED = os.path.join(EX.REPO, 'build', 'yam_folded.json')


def folded_posture():
    if os.path.exists(FOLDED):
        return np.array(json.load(open(FOLDED)))
    m = mujoco.MjModel.from_xml_path(EX.YAM_XML)
    d = mujoco.MjData(m)
    pts = []
    for g in range(m.ngeom):
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append((g, v[::max(1, len(v) // 120)]))
    rng = np.random.default_rng(0)
    lo, hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
    best = None
    for _ in range(20000):
        q = rng.uniform(lo, hi)
        q[5] = 0
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        W = np.vstack([p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in pts])
        r = np.linalg.norm(W, axis=1).max()
        # compact around the base and not reaching behind the mount (base z < 0)
        score = r + 2 * max(0.0, -W[:, 2].min())
        if best is None or score < best[0]:
            best = (score, r, q)
    print('folded posture: radius %.0f mm' % (best[1] * 1000), np.round(best[2], 2).tolist())
    json.dump(best[2].tolist(), open(FOLDED, 'w'))
    return best[2]


def hanging_seeds(arm, b, yf, drop=0.05):
    """Outer-axis guesses that hang the YAM base over point b: for each boom yaw, the rail x, column z and boom
    length that put the boom end above b (horizontal reach = boom + ~0.27 m of slides and tilt head; base sits
    ~0.06 m below the tilt axis, the boom axis 0.13 m below the column foot)."""
    import params as P
    s = 1 if arm.side == 'L' else -1
    ry = s * P.ARM['rail_y'] / 1000
    out = []
    for a in np.linspace(0.05, 0.45, 9):     # boom comes in from behind the open front door, angled forward
        c = np.cos(a)
        r = (ry - b[1]) / (s * c)
        q = np.zeros(arm.n)
        q[0] = b[0] - r * np.sin(a)
        q[1] = b[2] + 0.06 + drop + 0.13
        q[2] = a
        q[3] = r - 0.27
        q[4], q[5], q[6] = drop, 0.0, np.radians(90)
        q[NB:] = yf
        if np.all(q[:NB] >= arm.lo[:NB]) and np.all(q[:NB] <= arm.hi[:NB]):
            out.append(q)
    return out


def solve_base(m, d, arm, q_init, pos, axis, iters=400):
    """Outer axes only: YAM base body at pos with its z axis along `axis`; YAM joints as in q_init. Shell contacts
    push the arm away from the car (same rows as reach.ik), so it settles on a low boom / short drop."""
    b = m.body('%s_base' % arm.side).id
    q = q_init.copy()
    jp, jr, jc = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    idx = arm.dadr[:NB]
    want = R.CLEAR + 0.005           # small buffer: the hanging point only needs to be within a few cm
    for _ in range(iters):
        d.qpos[arm.qadr] = q
        mujoco.mj_fwdPosition(m, d)
        x, z = d.xpos[b], d.xmat[b].reshape(3, 3)[:, 2]
        ep, ea = pos - x, np.cross(z, axis)
        dmin, cons = _outer_contacts(m, d, arm)
        if np.linalg.norm(ep) < 0.01 and np.linalg.norm(ea) < 0.02 and dmin >= R.CLEAR:
            break
        rows, errs = [], []
        for cp, body, push, dist in cons:
            if dist < want:
                mujoco.mj_jac(m, d, jc, None, cp, body)
                rows.append(3.0 * push @ jc[:, idx]); errs.append(3.0 * (want - dist))
        mujoco.mj_jacBody(m, d, jp, jr, b)
        J = np.vstack([jp[:, idx], 0.5 * jr[:, idx]] + rows)
        e = np.r_[ep, 0.5 * ea, errs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(J.shape[0]), e)
        q[:NB] = np.clip(q[:NB] + np.clip(dq, -0.1, 0.1), arm.lo[:NB], arm.hi[:NB])
    d.qpos[arm.qadr] = q
    mujoco.mj_fwdPosition(m, d)
    x, z = d.xpos[b], d.xmat[b].reshape(3, 3)[:, 2]
    return q, float(np.linalg.norm(pos - x)), float(np.degrees(np.arccos(np.clip(z @ axis, -1, 1)))), \
        float(_outer_contacts(m, d, arm)[0])


YAM_WORK = ('_link2', '_link3', '_link4', '_link5', '_gripper')


def _outer_contacts(m, d, arm):
    """Shell contacts of the outer arm + YAM base and first link only: at the station the YAM is in its working
    pose (checked by the sweep), so its folded links are left out here."""
    dmin, cons = R.shell_contacts(m, d, arm)
    keep = [c for c in cons if not m.body(c[1]).name.endswith(YAM_WORK)]
    return (min([c[3] for c in keep], default=1.0), keep)


_W = {}


def _init():
    _W['m'], _W['d'], _W['arms'] = R.load()


def _pair(job):
    si, q_station, side, p, n = job
    m, d, arms = _W['m'], _W['d'], _W['arms']
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    lo0, hi0 = arm.lo.copy(), arm.hi.copy()
    q_station = np.asarray(q_station)
    arm.lo[:NB] = q_station[:NB]
    arm.hi[:NB] = q_station[:NB]
    rng = np.random.default_rng(si * 7919 + int(abs(p[0] * 1e5)) % 1009)
    ok = False
    try:
        for sq in [q_station] + [np.r_[q_station[:NB], rng.uniform(arm.lo[NB:], arm.hi[NB:])] for _ in range(4)]:
            _, ok = CP.step_ik(R, m, d, arm, np.asarray(p), np.asarray(n), sq, iters=150)
            if ok:
                break
    finally:
        arm.lo[:], arm.hi[:] = lo0, hi0
    return si, ok


def stations(side='R'):
    m, d, arms = R.load()
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    yf = folded_posture()
    cells = CU.cushion_cells(scanshell.scan_points('car_1'), side)
    P = np.array([c['p'] for c in cells])
    N = np.array([c['n'] for c in cells])
    centre, normal = P.mean(0), N.mean(0) / np.linalg.norm(N.mean(0))
    rng = np.random.default_rng(2)
    out = []
    for h in (0.25, 0.30, 0.35):
        for off in ((0, 0), (0.06, 0), (-0.06, 0)):
            pos = centre + normal * h + np.array([off[0], off[1], 0])
            best = None
            for q0 in hanging_seeds(arm, pos, yf):
                q, ep, ea, dmin = solve_base(m, d, arm, q0, pos, -normal)
                if ep < 0.03 and ea < 5 and (best is None or dmin > best[3]):
                    best = (q, ep, ea, dmin)
            if best and best[3] >= R.CLEAR:
                out.append(dict(h=h, off=off, q=best[0].tolist(), clear=best[3]))
                print('h %.2f off %s: station clear %.0f mm' % (h, off, best[3] * 1000), flush=True)
            else:
                print('h %.2f off %s: %s' % (h, off, 'no clear station' if best else 'not reachable'), flush=True)
    return out, cells


def main(side='R'):
    t0 = time.time()
    sts, cells = stations(side)
    if not sts:
        raise SystemExit('no clear hanging station above the cushion')
    rows = CS.strips(cells)
    m, d, arms = R.load()
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    pts = [(R.contact_point({side: arm}, p, n).tolist(), n.tolist()) for row in rows for p, n in row]
    jobs = [(si, s['q'], side, p, n) for si, s in enumerate(sts) for p, n in pts]
    with mp.Pool(mp.cpu_count() - 2, initializer=_init) as pool:
        res = pool.map(_pair, jobs, chunksize=4)
    cnt = [0] * len(sts)
    for si, ok in res:
        cnt[si] += ok
    for s, c in zip(sts, cnt):
        s['reach'] = c
        print('station h %.2f off %s: YAM alone reaches %d / %d waypoints (clear %.0f mm)' % (
            s['h'], s['off'], c, len(pts), s['clear'] * 1000))
    json.dump(dict(stations=sts, n=len(pts)), open(os.path.join(EX.REPO, 'build', 'cushion_down.json'), 'w'))
    print('%.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'R')
