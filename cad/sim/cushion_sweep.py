"""Seat-cushion proof of concept: approach from outside the car, sweep the whole cushion, retreat; animate it.

    python cad/sim/cushion_sweep.py [L|R]     -> build/cushion_plan.json, web/anim/ (links GLB + motion), report

1. Cushion: cushion.cushion_cells (scan mesh + splat height map), for the arm's side.
2. Strips: boustrophedon rows along the cushion's long axis, STRIP mm apart (brush width minus overlap), waypoints
   every WP mm; each waypoint snapped onto the real surface (reach.contact_point) with the local normal.
3. Execution: the first waypoint is solved fresh (many seeds); the arm then follows each strip by continuous IK
   (shell >= reach.CLEAR on every link, pad >= scanshell.PAD_CLEAR, checked at each waypoint and along each step).
   Between strips: lift LIFT mm along the normal, move, lower; blocked moves fall back to RRT-Connect.
4. Approach / retreat: parked (mast up, boom in, YAM folded, at the rail end) -> yaw the boom out along the car
   -> drive along the rail -> lower the column -> yaw in -> extend boom, drop, shift -> unfold the YAM above the
   cushion -> touch down. Each stage is checked; a blocked stage is replaced by an RRT-Connect plan.
Every animation frame is shell-checked again at the end; the worst clearance is reported.
"""
import json
import math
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
import export_mjcf as EX  # noqa: E402
import plan_rrt as PR  # noqa: E402
import reach as R  # noqa: E402
import scanshell  # noqa: E402

TOOL = 'vac_brush'
STRIP = 0.090            # m between strips (120 mm brush, 25 % overlap)
WP = 0.025               # m between waypoints along a strip
LIFT = 0.040             # m lift between strips
FPS = 30
SPEED = dict(transit=0.7, approach=0.3, sweep=0.2)    # joint inf-norm per s; sweep in m/s along the surface (2x: sim only, user 2026-10-11)


def strips(cells):
    P = np.array([c['p'] for c in cells])
    N = np.array([c['n'] for c in cells])
    c0 = P[:, :2].mean(0)
    u, s, vt = np.linalg.svd(P[:, :2] - c0)
    ax, ac = vt[0], vt[1]                                   # long axis, across
    t, w = (P[:, :2] - c0) @ ax, (P[:, :2] - c0) @ ac
    rows = []
    for k, wv in enumerate(np.arange(w.min() + STRIP / 2, w.max(), STRIP)):
        sel = np.abs(w - wv) < CU.CELL * 0.9
        if sel.sum() < 2:
            continue
        ts = np.arange(t[sel].min() + 0.02, t[sel].max() - 0.02 + 1e-9, WP)
        if k % 2:
            ts = ts[::-1]
        row = []
        for tv in ts:
            xy = c0 + ax * tv + ac * wv
            dist = np.linalg.norm(P[:, :2] - xy, axis=1)
            if dist.min() > CU.CELL * 1.2:
                continue
            j = np.argsort(dist)[:4]
            n = N[j].mean(0)
            row.append((np.r_[xy, P[j, 2].mean()], n / np.linalg.norm(n)))
        if len(row) >= 2:
            rows.append(row)
    return rows


def clear_q(m, d, arm, q):
    return PR.clear(m, d, arm, np.asarray(q))


def segment(m, d, arm, qa, qb, rng, label, iters=6000):
    """Straight move if clear, else RRT-Connect. Returns list of waypoints (joint vectors)."""
    qa, qb = np.asarray(qa), np.asarray(qb)
    if PR.edge_clear(m, d, arm, qa, qb):
        return [qa, qb], 'straight'
    path = PR.plan(m, d, arm, qa, qb, rng, iters=iters)
    if path is None:
        raise RuntimeError('no collision-free path for stage: ' + label)
    return path, 'rrt (%d nodes)' % len(path)


def main(side=None):
    t0 = time.time()
    m, d, arms = R.load()
    rng = np.random.default_rng(11)
    cloud = scanshell.scan_points('car_1')
    if side is None:
        rr = json.load(open(os.path.join(EX.REPO, 'build', 'cushion_reach.json'), encoding='utf-8'))['results']
        score = {s: sum(r['ok'] for r in rr if r['side'] == s) / max(1, sum(r['side'] == s for r in rr))
                 for s in ('L', 'R')}
        side = max(score, key=score.get)
        print('reach test:', {k: '%.0f %%' % (100 * v) for k, v in score.items()}, '-> sweeping side', side)
    arm = arms[side]
    arm.set_tool(TOOL)
    cells = CU.cushion_cells(cloud, side)
    rows = strips(cells)
    print('%d cushion cells, %d strips, %d waypoints' % (len(cells), len(rows), sum(len(r) for r in rows)))

    # --- first contact: fresh solve, many seeds
    R.park(m, d, arms)
    q_park = d.qpos[arm.qadr].copy()
    first = None
    for row in rows:
        for p, n in row[:3]:
            r = R.solve(m, d, {side: arm}, dict(p=p.tolist(), n=n.tolist(), tool=TOOL), rng, seeds=24)
            if r['ok']:
                first = (r, row, p, n)
                break
        if first:
            break
    if first is None:
        raise SystemExit('no reachable start on the cushion')
    r0 = first[0]
    q_touch, q_hover = np.array(r0['q']), np.array(r0['approach']['q'])

    # --- sweep: continuous IK along each strip; a gap or a new strip = lift, planned move, fresh solve, touch down
    sweep_frames, sweep_clean, reached, missed = [], [], [], 0

    def emit(path, speed, cleaning=False):
        for f in PR.densify(path, FPS, speed)[1:]:
            sweep_frames.append(f); sweep_clean.append(cleaning)

    # fresh solves for every waypoint, in parallel; the sequencing below only stitches them together
    import multiprocessing as mp_
    jobs = [((ri, wi), side, R.contact_point({side: arm}, p, n).tolist(), n.tolist())
            for ri, row in enumerate(rows) for wi, (p, n) in enumerate(row)]
    with mp_.Pool(int(os.environ.get('CIS_WORKERS', mp_.cpu_count() - 2)), initializer=CU._init) as pool:
        pre = dict(pool.map(CU._presolve, jobs, chunksize=1))
    print('pre-solved %d / %d waypoints' % (sum(r['ok'] for r in pre.values()), len(pre)), flush=True)
    q, in_contact, last = q_hover, False, None
    for ri, row in enumerate(rows):
        got = 0
        for wi, (p, n) in enumerate(row):
            pc = R.contact_point({side: arm}, p, n)
            if in_contact:
                qn, good = CP.step_ik(R, m, d, arm, pc, n, q, iters=80)
                if good and PR.edge_clear(m, d, arm, q, qn):
                    nf = max(1, int(round(np.linalg.norm(pc - last) / SPEED['sweep'] * FPS)))
                    for k in range(1, nf + 1):
                        sweep_frames.append(q + (qn - q) * k / nf); sweep_clean.append(True)
                    q, last = qn, pc
                    reached.append(pc); got += 1
                    continue
                hov, ok = CP.step_ik(R, m, d, arm, last + n * LIFT, n, q, iters=120)   # gap: lift off here
                if ok and PR.edge_clear(m, d, arm, q, hov):
                    emit([q, hov], SPEED['approach']); q = hov
                in_contact = False
            r = pre[(ri, wi)]
            if not r['ok']:
                missed += 1
                continue
            hov, touch = np.array(r['approach']['q']), np.array(r['q'])
            try:
                path, how = segment(m, d, arm, q, hov, rng, 'move to strip %d' % ri, iters=400)   # short hop
            except RuntimeError:
                missed += 1
                continue
            emit(path, SPEED['approach'])
            emit([hov, touch], SPEED['approach'])
            q, last, in_contact = touch, np.array(r['p_contact']), True
            reached.append(last); got += 1
        if in_contact:                                       # lift at the end of the strip
            hov, ok = CP.step_ik(R, m, d, arm, last + row[-1][1] * LIFT, row[-1][1], q, iters=120)
            if ok and PR.edge_clear(m, d, arm, q, hov):
                emit([q, hov], SPEED['approach']); q = hov
            in_contact = False
        print('strip %d: %d / %d waypoints' % (ri, got, len(row)), flush=True)

    # --- approach from outside the car (staged), touch down, and retreat
    s = 1 if side == 'L' else -1
    i_x, i_z, i_yaw, i_boom = 0, 1, 2, 3
    yaw_out = arm.hi[i_yaw] if r0['q'][0] < q_park[0] else arm.lo[i_yaw]   # swing the boom along the car
    st = [q_park.copy()]
    a = q_park.copy(); a[i_yaw] = yaw_out; st.append(a.copy())              # yaw out at the rail end
    a[i_x] = q_hover[i_x]; st.append(a.copy())                              # drive along the rail
    a[i_z] = q_hover[i_z]; st.append(a.copy())                              # lower the column
    a[i_yaw] = q_hover[i_yaw]; st.append(a.copy())                          # yaw in
    for k in range(i_boom, arm.n - 6):
        a[k] = q_hover[k]
    st.append(a.copy())                                                     # boom, drop, shift
    st.append(q_hover.copy())                                               # unfold the YAM
    labels = ['yaw out', 'drive along the rail', 'lower the column', 'yaw in', 'extend boom + slides',
              'unfold YAM']
    approach = []
    for qa, qb, lab in zip(st[:-1], st[1:], labels):
        path, how = segment(m, d, arm, qa, qb, rng, lab)
        print('approach %-22s %s' % (lab, how), flush=True)
        approach.append((lab, path))
    retreat_path, how = segment(m, d, arm, q, q_hover, rng, 'leave cushion')
    back = []
    for qa, qb, lab in zip(st[::-1][:-1], st[::-1][1:], labels[::-1]):
        path, how = segment(m, d, arm, qa, qb, rng, 'retreat ' + lab)
        back.append(path)

    # --- frames
    frames, tips, clean, marks = [], [], [], []
    def add(path, speed, label=None):
        if label:
            marks.append((len(frames), label))
        for f in PR.densify(path, FPS, speed):
            frames.append({side: f}); tips.append(None); clean.append(False)
    for k in range(FPS):                                                    # 1 s parked
        frames.append({side: q_park}); tips.append(None); clean.append(False)
    for lab, path in approach:
        add(path, SPEED['transit'] if lab in ('drive along the rail', 'yaw out') else SPEED['approach'], lab)
    marks.append((len(frames), 'sweep the cushion'))
    for f, c in zip(sweep_frames, sweep_clean):
        frames.append({side: f}); tips.append(None); clean.append(c)
    add(retreat_path, SPEED['approach'], 'lift off')
    for path in back:
        add(path, SPEED['transit'])
    # tips + final shell check of every frame
    worst = 1.0
    for k, f in enumerate(frames):
        d.qpos[arm.qadr] = f[side]
        mujoco.mj_fwdPosition(m, d)
        tips[k] = d.site_xpos[arm.site].tolist()
        worst = min(worst, R.shell_contacts(m, d, arm)[0])
    # coverage of the cushion: cells within the brush footprint (r 55 mm) of a reached waypoint
    from scipy.spatial import cKDTree
    P = np.array([c['p'] for c in cells])
    covered = 0.0
    if reached:
        dd, _ = cKDTree(np.array(reached)[:, :2]).query(P[:, :2])
        covered = float(np.mean(dd < 0.055))
    meta = AE.export(m, d, arms, frames, tips, clean, os.path.join(EX.REPO, 'web', 'anim'), FPS)
    report = dict(side=side, cells=len(cells), strips=len(rows), waypoints=sum(len(r) for r in rows),
                  reached=len(reached), missed=missed, cushion_covered=covered, frames=len(frames),
                  seconds=len(frames) / FPS, min_clearance_mm=worst * 1000, marks=marks,
                  pad_clear_mm=scanshell.PAD_CLEAR * 1000, shell_mm=R.CLEAR * 1000,
                  compute_s=round(time.time() - t0))
    with open(os.path.join(EX.REPO, 'build', 'cushion_plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=1)
    mp_ = os.path.join(EX.REPO, 'web', 'anim', 'anim_motion.json')
    mj = json.load(open(mp_, encoding='utf-8'))
    mj['marks'], mj['report'] = marks, {k: v for k, v in report.items() if k != 'marks'}
    json.dump(mj, open(mp_, 'w', encoding='utf-8'))
    print(json.dumps({k: v for k, v in report.items() if k != 'marks'}, indent=1))
    print('stages:', marks)
    return report


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
