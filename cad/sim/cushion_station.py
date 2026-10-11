"""Seat-cushion proof of concept, station version (the method the coverage literature uses):

1. Station: the big arm (rail x, column z, yaw, boom, drop, shift) is held at ONE pose while the YAM alone
   sweeps the cushion. Candidates are the big-arm parts of fresh shell-checked solves of the sweep waypoints
   (cushion_sweep pre-solve, cached in build/cushion_presolve.json). For each candidate the YAM sweeps all strips
   (IK on the 6 YAM joints, seeded from the previous waypoint, shell + pad checked); the candidate that covers the
   most waypoints wins. Run in parallel.
2. Entry corridor: a probabilistic roadmap (PRM) over the big arm's 6 axes with the YAM folded, from the pose
   after driving along the rail (column up, boom swung along the car) to the station with the YAM folded. Edges are
   shell-checked; the open doors and roof rail make this a narrow passage, so samples are biased towards it.
3. Unfold the YAM at the station (YAM-only move, planned if blocked), touch down, sweep, lift, fold, leave by the
   same corridor, drive back. Every frame is shell-checked again; the animation goes to web/anim/.

    python cad/sim/cushion_station.py [R|L]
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
import anim_export as AE  # noqa: E402
import coverage_path as CP  # noqa: E402
import cushion as CU  # noqa: E402
import cushion_sweep as CS  # noqa: E402
import export_mjcf as EX  # noqa: E402
import plan_rrt as PR  # noqa: E402
import reach as R  # noqa: E402
import scanshell  # noqa: E402

NB = 6                   # big-arm axes: x, z, yaw, boom, drop, shift
FPS = 30
CACHE = os.path.join(EX.REPO, 'build', 'cushion_presolve.json')


def presolve(side, rows):
    if os.path.exists(CACHE):
        c = json.load(open(CACHE, encoding='utf-8'))
        if c.get('side') == side and c.get('n') == sum(len(r) for r in rows):
            return {tuple(map(int, k.split(','))): v for k, v in c['res'].items()}
    m, d, arms = R.load()
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    jobs = [((ri, wi), side, R.contact_point({side: arm}, p, n).tolist(), n.tolist())
            for ri, row in enumerate(rows) for wi, (p, n) in enumerate(row)]
    with mp.Pool(mp.cpu_count() - 2, initializer=CU._init) as pool:
        pre = dict(pool.map(CU._presolve, jobs, chunksize=1))
    json.dump(dict(side=side, n=len(jobs), res={'%d,%d' % k: v for k, v in pre.items()}), open(CACHE, 'w'))
    return pre


LOCK = 3                 # during the sweep only rail x, column z and yaw are frozen; boom, drop and shift move with
                         # the YAM (the straight extension that carries the brush along the cushion)


def locked(arm, station, n=None):
    """Freeze the first n big-arm axes at the station (IK clips to lo = hi)."""
    n = NB if n is None else n
    arm.lo[:n] = station[:n]
    arm.hi[:n] = station[:n]


_W = {}


def _init():
    _W['m'], _W['d'], _W['arms'] = R.load()
    _W['rows'] = None


def sweep_with_station(m, d, arm, rows, q_start, side, budget=None, plan_moves=True, n_seeds=8):
    """YAM-only sweep at the station in q_start[:NB]. Returns (frames, cleaning flags, reached points, missed).
    budget: seconds (scoring stops counting there); plan_moves: allow RRT for strip changes (final sweep only)."""
    t_end = None if budget is None else time.time() + budget
    lo0, hi0 = arm.lo.copy(), arm.hi.copy()
    locked(arm, q_start[:NB], LOCK)
    push0 = R.PUSH
    R.PUSH = 0.005           # small buffer above the 30 mm rule while sweeping, so the arm can move along surfaces
    frames, clean, reached, missed = [], [], [], 0
    q, last, in_contact = np.array(q_start), None, False
    rng_y = np.random.default_rng(7)
    try:
        for row in rows:
            for p, n in row:
                if t_end is not None and time.time() > t_end:
                    break
                pc = R.contact_point({side: arm}, p, n)
                if in_contact:
                    qn, good = CP.step_ik(R, m, d, arm, pc, n, q, iters=80)
                    if good and PR.edge_clear(m, d, arm, q, qn):
                        nf = max(1, int(round(np.linalg.norm(pc - last) / CS.SPEED['sweep'] * FPS)))
                        frames += [q + (qn - q) * k / nf for k in range(1, nf + 1)]
                        clean += [True] * nf
                        q, last = qn, pc
                        reached.append(pc)
                        continue
                    hov, ok = CP.step_ik(R, m, d, arm, last + n * CS.LIFT, n, q, iters=100)
                    if ok and PR.edge_clear(m, d, arm, q, hov):
                        f = PR.densify([q, hov], FPS, CS.SPEED['approach'])[1:]
                        frames += f; clean += [False] * len(f); q = hov
                    in_contact = False
                # already touching this point (the start pose)? begin brushing here
                ep_, ea_, dm_ = R.evaluate(m, d, arm, q, pc, n)
                if ep_ <= R.POS_TOL and ea_ <= arm.tol and dm_ >= R.CLEAR:
                    last, in_contact = pc, True
                    reached.append(pc)
                    continue
                # (re)start: hover above, then touch down, YAM only; several YAM seeds, keep the closest
                cand = None
                seeds = [q] + [np.r_[q[:NB], rng_y.uniform(arm.lo[NB:], arm.hi[NB:])] for _ in range(n_seeds)]
                for sq in seeds:
                    hov, ok1 = CP.step_ik(R, m, d, arm, pc + n * CS.LIFT, n, sq, iters=150)
                    if not ok1:
                        continue
                    qn, ok2 = CP.step_ik(R, m, d, arm, pc, n, hov, iters=120)
                    if ok2 and PR.edge_clear(m, d, arm, hov, qn):
                        dist = float(np.max(np.abs(hov - q)))
                        if cand is None or dist < cand[0]:
                            cand = (dist, hov, qn)
                if cand is None:
                    missed += 1
                    continue
                _, hov, qn = cand
                path = [q, hov] if PR.edge_clear(m, d, arm, q, hov) else (
                    PR.plan(m, d, arm, q, hov, np.random.default_rng(0), iters=600) if plan_moves else None)
                if path is None:
                    missed += 1
                    continue
                f = PR.densify(path, FPS, CS.SPEED['approach'])[1:] + PR.densify([hov, qn], FPS, CS.SPEED['approach'])[1:]
                frames += f; clean += [False] * len(f)
                q, last, in_contact = qn, pc, True
                reached.append(pc)
            if in_contact:
                hov, ok = CP.step_ik(R, m, d, arm, last + row[-1][1] * CS.LIFT, row[-1][1], q, iters=100)
                if ok and PR.edge_clear(m, d, arm, q, hov):
                    f = PR.densify([q, hov], FPS, CS.SPEED['approach'])[1:]
                    frames += f; clean += [False] * len(f); q = hov
                in_contact = False
    finally:
        arm.lo[:], arm.hi[:] = lo0, hi0
        R.PUSH = push0
    return frames, clean, reached, missed


def _eval_station(job):
    side, rows, q_start = job
    m, d, arms = _W['m'], _W['d'], _W['arms']
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    R.park(m, d, arms)
    frames, clean, reached, missed = sweep_with_station(m, d, arm, rows, np.array(q_start), side,
                                                        budget=90, plan_moves=False, n_seeds=4)
    return len(reached), q_start


def _pair(job):
    """(candidate index, station joint vector, side, contact point, normal) -> can the YAM alone put the brush there
    from this station (few YAM seeds, shell + pad checked)?"""
    ci, q_start, side, p, n = job
    m, d, arms = _W['m'], _W['d'], _W['arms']
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    lo0, hi0 = arm.lo.copy(), arm.hi.copy()
    locked(arm, np.asarray(q_start)[:NB])
    rng = np.random.default_rng(ci * 1000 + int(abs(p[0]) * 1e4) % 997)
    ok = False
    try:
        seeds = [np.asarray(q_start)] + [np.r_[np.asarray(q_start)[:NB], rng.uniform(arm.lo[NB:], arm.hi[NB:])]
                                         for _ in range(3)]
        for sq in seeds:
            _, ok = CP.step_ik(R, m, d, arm, np.asarray(p), np.asarray(n), sq, iters=150)
            if ok:
                break
    finally:
        arm.lo[:], arm.hi[:] = lo0, hi0
    return ci, ok


def folded(arm, q_park, big):
    q = np.array(q_park)
    q[:NB] = big
    return q


def prm_corridor(m, d, arm, q_park, qa, qb, rng, n_samples=2500, k=12):
    """Roadmap over the big-arm axes (YAM folded as in q_park) from qa to qb; samples biased to the box spanned by
    the two ends (the door corridor) plus uniform ones. Returns a list of full joint vectors or None."""
    lo, hi = arm.lo[:NB].copy(), arm.hi[:NB].copy()
    a, b = np.asarray(qa[:NB]), np.asarray(qb[:NB])
    box_lo, box_hi = np.minimum(a, b) - 0.15, np.maximum(a, b) + 0.15
    nodes = [a, b]
    for i in range(n_samples):
        s = rng.uniform(np.maximum(lo, box_lo), np.minimum(hi, box_hi)) if i % 3 else rng.uniform(lo, hi)
        if PR.clear(m, d, arm, folded(arm, q_park, s)):
            nodes.append(s)
    X = np.array(nodes)
    scale = np.maximum(hi - lo, 1e-6)
    from scipy.spatial import cKDTree
    tree = cKDTree(X / scale)
    import heapq
    dist = {0: 0.0}
    prev = {}
    pq = [(0.0, 0)]
    checked = {}
    while pq:
        dcur, i = heapq.heappop(pq)
        if i == 1:
            break
        if dcur > dist.get(i, 1e9):
            continue
        _, nb_ = tree.query(X[i] / scale, k=k + 1)
        for j in nb_[1:]:
            key = (min(i, j), max(i, j))
            if key not in checked:
                checked[key] = PR.edge_clear(m, d, arm, folded(arm, q_park, X[i]), folded(arm, q_park, X[j]))
            if not checked[key]:
                continue
            nd = dcur + float(np.linalg.norm((X[i] - X[j]) / scale))
            if nd < dist.get(j, 1e9):
                dist[j], prev[j] = nd, i
                heapq.heappush(pq, (nd, j))
    if 1 not in dist:
        return None, len(nodes)
    path, i = [], 1
    while i != 0:
        path.append(X[i]); i = prev[i]
    path.append(X[0])
    path = [folded(arm, q_park, s) for s in path[::-1]]
    return PR.shortcut(m, d, arm, path, rng, tries=200), len(nodes)


def main(side='R'):
    t0 = time.time()
    m, d, arms = R.load()
    rng = np.random.default_rng(3)
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    cloud = scanshell.scan_points('car_1')
    cells = CU.cushion_cells(cloud, side)
    rows = CS.strips(cells)
    n_wp = sum(len(r) for r in rows)
    pre = presolve(side, rows)
    cands = [v['q'] for v in pre.values() if v['ok']]
    print('%d waypoints, %d station candidates (%.0f s)' % (n_wp, len(cands), time.time() - t0), flush=True)

    # 1. station: most waypoints swept by the YAM alone
    sc_path = os.path.join(EX.REPO, 'build', 'cushion_station_scores.json')
    if os.path.exists(sc_path) and json.load(open(sc_path)).get('n') == len(cands):
        scores = [(s, q) for s, q in json.load(open(sc_path))['scores']]
    else:
        pts = [(R.contact_point({side: arm}, p, n).tolist(), n.tolist()) for row in rows for p, n in row]
        jobs = [(ci, list(q), side, p, n) for ci, q in enumerate(cands) for p, n in pts]
        with mp.Pool(mp.cpu_count() - 2, initializer=_init) as pool:
            res = pool.map(_pair, jobs, chunksize=4)
        cnt = [0] * len(cands)
        for ci, ok in res:
            cnt[ci] += ok
        scores = [(cnt[ci], list(q)) for ci, q in enumerate(cands)]
        json.dump(dict(n=len(cands), scores=[(s, list(q)) for s, q in scores]), open(sc_path, 'w'))
    scores.sort(key=lambda s: -s[0])
    R.park(m, d, arms)
    q_park = d.qpos[arm.qadr].copy()
    # transport posture: the YAM stretched along the boom (93 mm tall, 44 mm above the boom), not its zero pose
    # which folds 240 mm upwards into the roof edge and door frames
    q_park[NB:] = json.load(open(os.path.join(EX.REPO, 'build', 'yam_transport.json')))

    # 2. guided entry (the way a person gets in): column up, swing the boom along the car, drive to the door,
    #    swing towards the opening, lower, extend straight in (boom + drop + shift), unfold the YAM. Stations are
    #    tried best sweep score first; the first one whose entry is clear at every step wins.
    def entry(q_start, yaw_out):
        st = q_start[:NB]
        seq, labels = [q_park.copy()], []
        g = q_park.copy(); g[2] = yaw_out; seq.append(g.copy()); labels.append('swing the boom along the car')
        g[0] = st[0]; seq.append(g.copy()); labels.append('drive along the rail to the door')
        g[2] = st[2]; seq.append(g.copy()); labels.append('turn towards the door opening')
        g[1] = st[1]; seq.append(g.copy()); labels.append('lower the column')
        for back in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6):
            h = g.copy(); h[3] = max(arm.lo[3], st[3] - back); h[4], h[5] = st[4], st[5]
            if PR.clear(m, d, arm, h):
                break
        else:
            return None
        seq.append(h.copy()); labels.append('extend straight in through the opening')
        stages = []
        for qa, qb, lab in zip(seq[:-1], seq[1:], labels):
            if not PR.edge_clear(m, d, arm, qa, qb):
                return None
            stages.append((lab, [qa, qb]))
        unfold = PR.plan(m, d, arm, h, q_start, rng, iters=1500)
        if unfold is None:
            return None
        stages.append(('curve in: unfold the YAM over the cushion', unfold))
        return stages, h

    chosen = None
    ent_path = os.path.join(EX.REPO, 'build', 'cushion_entry_blocked.json')
    blocked = json.load(open(ent_path)) if os.path.exists(ent_path) else []
    for n_sw, qs in scores:
        if n_sw == 0:
            break
        qs = np.array(qs)
        for yaw_out in (arm.lo[2], arm.hi[2]):
            key = [round(float(v), 4) for v in qs[:NB]] + [round(float(yaw_out), 3)]
            if key in blocked:
                print('station with %d waypoints, yaw out %+.2f: entry blocked (cached)' % (n_sw, yaw_out), flush=True)
                continue
            res = entry(qs, yaw_out)
            if not res:
                blocked.append(key)
                json.dump(blocked, open(ent_path, 'w'))
            print('station with %d waypoints, yaw out %+.2f: entry %s' % (n_sw, yaw_out, 'clear' if res else 'blocked'),
                  flush=True)
            if res:
                chosen = (n_sw, qs, res)
                break
        if chosen:
            break
    if chosen is None:
        raise SystemExit('no station with a clear guided entry')
    best_n, q_start, (stages, q_stn) = chosen
    # start where the brush touches down: that waypoint's strip forwards and back, then the nearest strips
    d.qpos[arm.qadr] = q_start
    mujoco.mj_kinematics(m, d)
    tip0 = d.site_xpos[arm.site].copy()
    best_rw = min(((ri, wi) for ri, row in enumerate(rows) for wi in range(len(row))),
                  key=lambda rw: np.linalg.norm(rows[rw[0]][rw[1]][0] - tip0))
    r0, w0 = best_rw
    local = [rows[r0][w0:], rows[r0][:w0 + 1][::-1]]
    others = sorted([ri for ri in range(len(rows)) if ri != r0], key=lambda ri: abs(ri - r0))
    for ri in others:
        row = rows[ri]
        if np.linalg.norm(row[-1][0] - local[-1][-1][0]) < np.linalg.norm(row[0][0] - local[-1][-1][0]):
            row = row[::-1]
        local.append(row)
    frames_s, clean_s, reached, missed = sweep_with_station(m, d, arm, local, q_start, side, budget=300,
                                                            plan_moves=False, n_seeds=6)
    print('sweep at the chosen station: %d / %d waypoints' % (len(reached), n_wp), flush=True)

    # 3. frames
    frames, clean, marks = [], [], []
    def add(path, speed, label=None):
        if label:
            marks.append((len(frames), label))
        for f in PR.densify(path, FPS, speed):
            frames.append({side: f}); clean.append(False)
    for _ in range(FPS):
        frames.append({side: q_park}); clean.append(False)
    for lab, path in stages:
        add(path, CS.SPEED['transit'] if lab.startswith('drive') else CS.SPEED['approach'], lab)
    marks.append((len(frames), 'sweep the cushion'))
    for f, c in zip(frames_s, clean_s):
        frames.append({side: f}); clean.append(c)
    q_end = frames_s[-1] if frames_s else q_start
    back = PR.plan(m, d, arm, q_end, q_stn, rng, iters=1500)
    add(back or [q_end, q_stn], CS.SPEED['approach'], 'fold the YAM, back out')
    for lab, path in stages[-2::-1]:
        add(path[::-1], CS.SPEED['transit'] if lab.startswith('drive') else CS.SPEED['approach'])
    marks.append((len(frames) - 1, 'parked'))
    tips, worst = [], 1.0
    for f in frames:
        d.qpos[arm.qadr] = f[side]
        mujoco.mj_fwdPosition(m, d)
        tips.append(d.site_xpos[arm.site].tolist())
        worst = min(worst, R.shell_contacts(m, d, arm)[0])
    from scipy.spatial import cKDTree
    P = np.array([c['p'] for c in cells])
    covered = float(np.mean(cKDTree(np.array(reached)[:, :2]).query(P[:, :2])[0] < 0.055)) if reached else 0.0
    out = os.path.join(EX.REPO, 'web', 'anim')
    meta = AE.export(m, d, arms, frames, tips, clean, out, FPS)
    report = dict(side=side, cells=len(cells), strips=len(rows), waypoints=n_wp, reached=len(reached), missed=missed,
                  cushion_covered=covered, frames=len(frames), seconds=len(frames) / FPS,
                  min_clearance_mm=worst * 1000, station=q_start[:NB].round(3).tolist(),
                  compute_s=round(time.time() - t0))
    mj = json.load(open(os.path.join(out, 'anim_motion.json'), encoding='utf-8'))
    mj['marks'], mj['report'] = marks, report
    json.dump(mj, open(os.path.join(out, 'anim_motion.json'), 'w', encoding='utf-8'))
    json.dump(dict(report, marks=marks), open(os.path.join(EX.REPO, 'build', 'cushion_plan.json'), 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'R')
