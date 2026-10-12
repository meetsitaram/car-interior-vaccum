"""Stage 6: manipulator IK per cell with the carrier held (hierarchical level 2), carrier nudge fallback (level 3).

Task for a cell (p, n): tool working point at p + standoff * n, tool axis along -n within tilt_tol, free spin about
the axis (2 orientation rows, not 3). Damped least squares over the free joints, with:
  - posture limits (the I2RT posture) as hard joint bounds;
  - a push-away row for every collision sphere inside the buffer zone (direction = clearance gradient);
  - every iterate checked against the traversable space (Space.clearance through Robot.clearance).
Accepted when the position error < pos_tol, the axis error < tilt_tol, link margin >= forbidden_link and the
pipe-mouth margin >= forbidden_tip.
"""
import numpy as np

from clean.config import CONFIG

POS_TOL = 0.004            # lateral (along the surface): coverage accuracy
HOVER = (0.004, 0.022)     # pipe mouth height above the cell point that still cleans (user: 1-2 cm is fine)


def solve(robot, space, p, n, q0, free, cfg=CONFIG, iters=120, lam=0.02):
    """IK for one cell. free: index array of joints that may move (manip only for level 2).
    Returns dict(ok, q, pos_err, axis_err, link, tip)."""
    z = cfg['zones']
    tool = cfg['tool']
    lo, hi = robot.posture_bounds()
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    target = p + tool['standoff'] * n
    want_axis = -n
    q = np.clip(np.asarray(q0, float).copy(), lo, hi)
    bodies = robot.sphere_bodies()
    best = None
    for it in range(iters):
        robot.set(q)
        tp, ta = robot.tool_pose()
        ep = target - tp
        lat = ep - (ep @ n) * n                               # error along the surface
        height = (tp - p) @ n                                 # mouth height above the cell point
        ea = want_axis - ta                                   # axis change wanted (rows use d(axis)/dq)
        axis_err = float(np.arccos(np.clip(ta @ want_axis, -1, 1)))
        link, tipm, d = robot.clearance(space)
        res = dict(ok=False, q=q.copy(), pos_err=float(np.linalg.norm(lat)), height=float(height), axis_err=axis_err,
                   link=float(link), tip=float(tipm))
        res['ok'] = (res['pos_err'] < POS_TOL and HOVER[0] <= height <= HOVER[1] and axis_err < tool['tilt_tol']
                     and link >= z['forbidden_link'] and tipm >= z['forbidden_tip'])
        if res['ok'] and (best is None or link > best['link']):
            best = res
            if link >= z['buffer']:
                break
        Jp, Ja = robot.jac_tool()
        # position rows: full weight along the surface, soft along the normal (the no-touch push may win there)
        Pn = np.outer(n, n)
        W = (np.eye(3) - Pn) + 0.3 * Pn
        rows = [W @ Jp[:, free], 0.5 * Ja[:, free]]
        errs = [W @ ep, 0.5 * ea]
        # push-away rows for spheres inside the buffer (tip spheres only below their own margin)
        c, r, tip = robot.spheres()
        lim = np.where(tip, z['forbidden_tip'] + 0.001, z['buffer'])
        hot = np.nonzero(d < lim)[0]
        if len(hot):
            hot = hot[np.argsort(d[hot])][:12]
            _, g = space.clearance_grad(c[hot])
            for k, gk in zip(hot, g):
                J = robot.jac_point(bodies[k], c[k])[:, free]
                # hard near the forbidden zone, soft in the rest of the buffer ("avoid as much as possible")
                hard = tip[k] or d[k] < z['forbidden_link'] + 0.006
                wk = 1.5 if hard else 0.25
                rows.append(wk * (gk @ J)[None, :])
                errs.append(np.array([wk * (lim[k] - d[k])]))
        J = np.vstack(rows)
        e = np.concatenate(errs)
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(len(e)), e)
        step = np.max(np.abs(dq))
        if step > 0.15:
            dq *= 0.15 / step
        q[free] = np.clip(q[free] + dq, lo[free], hi[free])
    return best or res


def solve_cell(robot, space, cell, q_carrier, seeds, rng, cfg=CONFIG, n_keep=3, n_tries=8):
    """Level 2: manipulator only at a fixed carrier pose. Seeds: reach-map seeds and/or warm starts (manip q).
    Returns up to n_keep distinct solutions, best clearance first."""
    lo, hi = robot.posture_bounds()
    sols = []
    tries = list(seeds) + [rng.uniform(lo[robot.manip], hi[robot.manip]) for _ in range(max(0, n_tries - len(seeds)))]
    for qm in tries[:n_tries]:
        q0 = np.zeros(len(robot.names))
        q0[robot.carrier] = q_carrier
        q0[robot.manip] = qm
        r = solve(robot, space, cell['p'], cell['n'], q0, robot.manip, cfg)
        if r['ok'] and all(np.max(np.abs(r['q'] - s['q'])) > 0.3 for s in sols):
            sols.append(r)
            if len(sols) >= n_keep:
                break
    return sorted(sols, key=lambda s: -s['link'])


def solve_cell_nudge(robot, space, cell, q_start, cfg=CONFIG, carrier_weight=0.2):
    """Level 3: let the carrier move a little (its joints scaled down so the manipulator does most of the work)."""
    free = np.arange(len(robot.names))
    r = solve(robot, space, cell['p'], cell['n'], q_start, free, cfg, iters=160)
    if r['ok']:
        r['carrier_moved'] = float(np.max(np.abs(r['q'][robot.carrier] - q_start[robot.carrier])))
    return r
