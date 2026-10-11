"""Roomba-style coverage paths for the tool over the whole interior, inside the safety shell.

Every exposed face of every interior part (coverage.INTERIOR) becomes a patch. A patch is swept boustrophedon
(lawnmower): rows along its longer side, spaced by the tool width minus OVERLAP, waypoints every STEP mm, direction
alternating per row. Only the points that are exposed and face the cabin (coverage.py tests) are swept; hidden
stretches split a row.

Executing a patch with one arm:
  - each waypoint is solved by IK warm-started from the previous one (continuous motion), accepted only with the
    safety shell clear (reach.CLEAR) at the waypoint and along the joint-space step to it;
  - a waypoint that can't be reached continuously is solved fresh; the arm lifts APPROACH mm along the normal,
    transits and comes back down (a 'hop'); unreachable waypoints are logged as misses;
  - patches are joined by transits: lift, joint-space move checked for the shell, and if that is blocked a detour
    through the arm's safe pose outside the door (mast up, boom swung along the car, YAM folded).
Each patch goes to the arm that sweeps more of it. Tools in order: crevice vacuum (carpet, mats), brush vacuum
(seats), wet mop then dry wipe (hard trim, glass, headliner).

    python cad/sim/coverage_path.py          -> build/plan.json, build/plan_paths_<side>.stl (tool paths for
                                                Fusion), summary: swept area per part and arm, time estimate
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import coverage as CV  # noqa: E402
import model as M  # noqa: E402

TOOL_WIDTH = {'vac_crevice': 45, 'vac_brush': 120, 'mop_wet': 160, 'wipe_dry': 130}     # mm swept per pass
TOOL_SPEED = {'vac_crevice': 0.16, 'vac_brush': 0.24, 'mop_wet': 0.30, 'wipe_dry': 0.40}  # m/s along the path (2x for sim)
TOOL_ORDER = ['vac_crevice', 'vac_brush', 'mop_wet', 'wipe_dry']
OVERLAP = 0.2
STEP = 50                # mm between waypoints along a row
JOINT_SPEED = np.array([0.8, 0.4, 1.6, 0.6] + [3.0] * 7)   # m/s or rad/s: big-arm axes, then (pitch) + YAM
DQ_CHECK = 0.03          # joint-space resolution of the shell check along moves (m or rad)


# ---------------------------------------------------------------- patches

def patches(model, data):
    """Exposed, cabin-facing faces as rows of waypoints: dict(part, face, tool, rows=[[(p mm, n), ...], ...])."""
    import mujoco
    m = M.Model()
    M.car(m)
    car = m.pieces
    gid = np.zeros(1, np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)

    def ok(p, n):
        if any(CV.in_piece(o, p + n * 5) for o in car):
            return False
        if not (-1700 < p[0] < 1000 and p[2] > CV.C['floor_z'] - 20 and p[2] < CV.C['roof_z']):
            return False
        o = (p + n * 20) / 1000
        for e in CV.EYES:
            v = np.array(e) / 1000 - o
            dist = np.linalg.norm(v)
            if np.dot(v, n) > 0:
                hit = mujoco.mj_ray(model, data, o, v / dist, groups, 1, -1, gid)
                if hit < 0 or hit > dist:
                    return True
        return False

    out = []
    for piece in car:
        if not piece.name.startswith(CV.INTERIOR):
            continue
        tool = CV.TOOL_BY_LOOK.get(piece.look, 'wipe_dry')
        width = TOOL_WIDTH[tool] * (1 - OVERLAP)
        for si, s in enumerate(piece.shapes):
            for fi, (origin, eu, ev, lu, lv, normal) in enumerate(faces_of(s)):
                if lu < lv:                                  # rows along the longer side
                    eu, ev, lu, lv = ev, eu, lv, lu
                nrows = max(1, int(math.ceil(lv / width)))
                rows = []
                for r in range(nrows):
                    v = (r + 0.5) * lv / nrows
                    us = np.arange(STEP / 2, lu, STEP)
                    if r % 2:
                        us = us[::-1]                        # boustrophedon
                    run = []
                    for u in us:
                        p = origin + eu * u + ev * v
                        n = normal(p)
                        if ok(p, n):
                            run.append(((p + n * CV.LIFT).tolist(), n.tolist()))
                        elif run:
                            rows.append(run)
                            run = []
                    if run:
                        rows.append(run)
                if rows:
                    out.append(dict(part=piece.name, face='%d.%d' % (si, fi), tool=tool, rows=rows,
                                    n_pts=sum(len(r) for r in rows), area=lu * lv / 1e6))
    return out


def faces_of(shape):
    """Faces as (origin corner, u dir, v dir, u length, v length, normal(p)) in mm."""
    out = []
    if shape[0] == 'box':
        c, R, h = CV.box_frame(shape)
        for k in range(3):
            for sgn in (1, -1):
                i, j = [a for a in range(3) if a != k]
                nrm = sgn * R[k]
                origin = c + nrm * h[k] - R[i] * h[i] - R[j] * h[j]
                out.append((origin, R[i], R[j], 2 * h[i], 2 * h[j], lambda p, nrm=nrm: nrm))
    elif shape[0] == 'cyl':
        _, a, b, r0, r1 = shape
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        L = np.linalg.norm(d)
        ez = d / L
        r = max(r0, r1)
        # unrolled: u along the axis, v around (approximated by sampling the axis-normal at each point)
        ex = np.cross(ez, [1, 0, 0] if abs(ez[0]) < 0.9 else [0, 1, 0])
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        n_around = max(6, int(2 * math.pi * r // 60))
        for k in range(n_around):
            ang = 2 * math.pi * (k + 0.5) / n_around
            nrm = math.cos(ang) * ex + math.sin(ang) * ey
            out.append((a + nrm * r, ez, np.cross(nrm, ez), L, 1.0, lambda p, nrm=nrm: nrm))
    return out


# ---------------------------------------------------------------- execution with one arm

_W = {}


def _init():
    import reach as R
    _W['R'] = R
    _W['m'], _W['d'], _W['arms'] = R.load()
    _W['rng'] = np.random.default_rng(os.getpid())


def path_clear(R, model, data, arm, qa, qb):
    """Shell clear along the straight joint-space move qa -> qb."""
    import mujoco
    steps = max(1, int(np.max(np.abs(np.asarray(qb) - np.asarray(qa))) / DQ_CHECK))
    for k in range(1, steps + 1):
        data.qpos[arm.qadr] = qa + (qb - qa) * k / steps
        mujoco.mj_fwdPosition(model, data)
        if R.shell_contacts(model, data, arm)[0] < R.CLEAR:
            return False
    return True


def step_ik(R, model, data, arm, p, n, q0, iters=60):
    q, ep, ea, dmin = R.ik(model, data, arm, np.asarray(p), np.asarray(n), q0, iters=iters)
    good = ep <= R.POS_TOL and ea <= arm.tol and dmin >= R.CLEAR
    return q, good


def run_patch(R, model, data, arm, patch, rng):
    """Sweep one patch with one arm. Returns dict with the executed segments and the waypoints reached."""
    arm.set_tool(patch['tool'])
    segs, reached, missed, q = [], 0, 0, None
    for row in patch['rows']:
        stroke = []
        for p, n in row:
            p, n = np.asarray(p) / 1000.0, np.asarray(n)           # waypoints are stored in mm, the IK works in m
            p = R.contact_point({arm.side: arm}, p, n)               # onto the real surface (scan + splat)
            good = False
            if q is not None and stroke:
                qn, good = step_ik(R, model, data, arm, p, n, q)
                good = good and path_clear(R, model, data, arm, q, qn)
            if not good:                                     # fresh solve, then a hop (lift - transit - land)
                r = R.solve(model, data, dict(((arm.side, arm),)), dict(p=p.tolist(), n=n.tolist(),
                                                                         tool=patch['tool']), rng, seeds=4)
                if not r['ok']:
                    missed += 1
                    if stroke:
                        segs.append(dict(kind='clean', q=stroke))
                        stroke = []
                    continue
                qn = np.array(r['q'])
                if stroke:
                    segs.append(dict(kind='clean', q=stroke))
                    stroke = []
                segs.append(dict(kind='hop', q_from=None if q is None else q.tolist(),
                                 q_lift=r['approach']['q'], q_to=qn.tolist()))
            q = qn
            stroke.append(q.tolist())
            reached += 1
        if stroke:
            segs.append(dict(kind='clean', q=stroke))
    return dict(segs=segs, reached=reached, missed=missed)


def _patch_job(job):
    R, model, data, arms, rng = _W['R'], _W['m'], _W['d'], _W['arms'], _W['rng']
    patch, sides = job
    best = None
    for side in sides:
        R.park(model, data, arms)
        res = run_patch(R, model, data, arms[side], patch, rng)
        res['side'] = side
        if best is None or res['reached'] > best['reached']:
            best = res
        if best['missed'] == 0:
            break
    return dict(patch, **best)


# ---------------------------------------------------------------- whole plan

def tip_of(R, model, data, arm, q):
    import mujoco
    data.qpos[arm.qadr] = q
    mujoco.mj_kinematics(model, data)
    return (data.site_xpos[arm.site] * 1000).tolist()


def move_time(qa, qb, n):
    js = np.concatenate([JOINT_SPEED[:4], np.full(n - 4, 1.5)])
    return float(np.max(np.abs(np.asarray(qb) - np.asarray(qa)) / js))


def summarize(plan, model, data, arms, R):
    stats = defaultdict(lambda: [0, 0, 0.0])
    t_clean = defaultdict(float)
    t_move = defaultdict(float)
    for pr in plan:
        k = pr['part'].rstrip(' LR') if pr['part'][-2:] in (' L', ' R') else pr['part']
        stats[k][0] += pr['reached']
        stats[k][1] += pr['n_pts']
        arm = arms[pr['side']]
        for s in pr['segs']:
            if s['kind'] == 'clean':
                t_clean[pr['side']] += len(s['q']) * STEP / 1000 / TOOL_SPEED[pr['tool']]
            elif s['q_from'] is not None:
                t_move[pr['side']] += (move_time(s['q_from'], s['q_lift'], arm.n)
                                       + move_time(s['q_lift'], s['q_to'], arm.n) + 1.0)
    return stats, t_clean, t_move


def path_meshes(plan, model, data, arms, R, out_dir):
    """Tool-tip paths as thin tubes (clean strokes) per arm, for Fusion."""
    import trimesh
    for side in ('L', 'R'):
        tubes = []
        for pr in plan:
            if pr['side'] != side:
                continue
            arms[side].set_tool(pr['tool'])
            for s in pr['segs']:
                if s['kind'] != 'clean' or len(s['q']) < 2:
                    continue
                pts = np.array([tip_of(R, model, data, arms[side], q) for q in s['q']])
                for a, b in zip(pts[:-1], pts[1:]):
                    if np.linalg.norm(b - a) > 1:
                        tubes.append(trimesh.creation.cylinder(radius=4, segment=[a, b], sections=6))
        if tubes:
            trimesh.util.concatenate(tubes).export(os.path.join(out_dir, 'plan_paths_%s.stl' % side))


def main(limit=None):
    import reach as R
    t0 = time.time()
    model, data, arms = R.load()
    ps = patches(model, data)
    ps.sort(key=lambda p: TOOL_ORDER.index(p['tool']))
    if limit:
        ps = ps[:limit]
    print('%d patches, %d waypoints (%.0f s)' % (len(ps), sum(p['n_pts'] for p in ps), time.time() - t0))
    jobs = []
    for p in ps:
        y = np.mean([w[0][1] for row in p['rows'] for w in row])
        jobs.append((p, ('L', 'R') if y >= 0 else ('R', 'L')))
    with mp.Pool(int(os.environ.get('CIS_WORKERS', mp.cpu_count() - 2)), initializer=_init) as pool:
        plan = pool.map(_patch_job, jobs, chunksize=1)
    build = os.path.join(M.REPO, 'build')
    with open(os.path.join(build, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh)
    stats, t_clean, t_move = summarize(plan, model, data, arms, R)
    tot = sum(v[0] for v in stats.values()), sum(v[1] for v in stats.values())
    print('swept %d / %d waypoints (%.0f %%) with the %d mm shell, %.0f s' % (
        tot[0], tot[1], 100 * tot[0] / tot[1], R.CLEAR * 1000, time.time() - t0))
    for k, (a, n, _) in sorted(stats.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1])):
        print('  %-22s %4d / %4d  %3.0f %%' % (k, a, n, 100 * a / max(1, n)))
    for s in ('L', 'R'):
        print('arm %s: cleaning %.1f min, moves %.1f min, patches %d' % (
            s, t_clean[s] / 60, t_move[s] / 60, sum(1 for p in plan if p['side'] == s)))
    path_meshes(plan, model, data, arms, R, build)
    return plan


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
