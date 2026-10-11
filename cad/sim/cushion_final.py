"""Cushion proof of concept, final layout (the user's): enter folded, place the YAM beside the cushion, outer arm
locked, the YAM alone sweeps the cushion; then fold and leave. Animation to web/anim/.

Station: the best of build/side_stations_scored.json (table_station.py + hanging_score.py): YAM base sideways (tilt 0,
base axis along the boom), just past the cushion's door-side edge, 15-25 cm above it.

Sequence (every step shell-checked; blocked steps fall back to RRT-Connect):
  parked (column up, boom in, YAM folded in its rest pose) -> swing the boom along the car -> drive along the rail
  to the door -> turn towards the opening -> lower the column -> extend in (boom, drop, shift) to the station ->
  unfold the YAM onto the cushion -> sweep (outer arm locked, YAM only) -> fold -> back out the same way -> park.

    python cad/sim/cushion_final.py
"""
import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def main():
    import anim_export as AE
    import coverage_path as CP
    import cushion as CU
    import cushion_down as CD
    import cushion_station as ST
    import cushion_sweep as CS
    import export_mjcf as EX
    import plan_rrt as PR
    import reach as R
    import scanshell
    NB, FPS = 7, 30
    t0 = time.time()
    m, d, arms = R.load()
    side = 'R'
    arm = arms[side]
    arm.set_tool(CS.TOOL)
    rng = np.random.default_rng(5)
    sts = json.load(open(os.path.join(EX.REPO, 'build', 'side_stations_scored.json')))
    cells = CU.cushion_cells(scanshell.scan_points('car_1'), side)
    rows = CS.strips(cells)
    n_wp = sum(len(r) for r in rows)
    yf = CD.folded_posture()
    R.park(m, d, arms)
    q_park = d.qpos[arm.qadr].copy()
    q_park[NB:] = yf
    ST.NB, ST.LOCK = NB, NB                     # sweep: the whole outer arm stays fixed, the YAM alone moves

    def entry(q_station, yaw_out):
        """Swing out, drive to the door, turn to a lowering angle where the folded YAM comes down in the gap between
        the open doors, lower, then curve in (yaw + boom + slides) to the station."""
        g0 = q_park.copy(); g0[2] = yaw_out
        g1 = g0.copy(); g1[0] = q_station[0]
        if not (PR.edge_clear(m, d, arm, q_park, g0) and PR.edge_clear(m, d, arm, g0, g1)):
            return None, 'drive along the rail'
        for yaw_dn in sorted(np.linspace(arm.lo[2], arm.hi[2], 25), key=lambda y: abs(y - q_station[2])):
            g2 = g1.copy(); g2[2] = yaw_dn
            g3 = g2.copy(); g3[1] = q_station[1]
            if not (PR.edge_clear(m, d, arm, g1, g2) and PR.edge_clear(m, d, arm, g2, g3)):
                continue
            g4 = g3.copy(); g4[2] = q_station[2]; g4[3:NB] = q_station[3:NB]
            curve = [g3, g4] if PR.edge_clear(m, d, arm, g3, g4) else PR.plan(m, d, arm, g3, g4, rng, iters=1500)
            if curve is None:
                continue
            return [('swing the boom along the car', [q_park, g0]), ('drive along the rail to the door', [g0, g1]),
                    ('turn to the gap between the open doors', [g1, g2]), ('lower the column', [g2, g3]),
                    ('curve in towards the seat, extend', curve)], g4
        return None, 'lower the column (no gap angle)'

    for st in sts:
        q_station = np.array(st['q'])
        q_station[NB:] = yf
        stages = None
        for yaw_out in (arm.lo[2], arm.hi[2]):
            stages, info = entry(q_station, yaw_out)
            print('station base %s (YAM alone %d / %d): entry yaw out %+.2f %s' % (
                [round(v, 2) for v in st['base']], st['reach'], n_wp, yaw_out,
                'clear' if stages else 'blocked at: ' + info), flush=True)
            if stages:
                break
        if not stages:
            continue
        q_in = info
        # first contact: YAM only, outer arm locked, nearest waypoint to the base that the YAM reaches
        lo0, hi0 = arm.lo.copy(), arm.hi.copy()
        ST.locked(arm, q_station, NB)
        first = None
        order = sorted(((ri, wi) for ri, row in enumerate(rows) for wi in range(len(row))),
                       key=lambda rw: np.linalg.norm(rows[rw[0]][rw[1]][0][:2] - np.array(st['base'][:2])))
        for ri, wi in order[:15]:
            p, n = rows[ri][wi]
            pc = R.contact_point({side: arm}, p, n)
            for k in range(10):
                q0 = np.r_[q_station[:NB], rng.uniform(arm.lo[NB:], arm.hi[NB:])]
                q, ep, ea, dm = R.ik(m, d, arm, pc, n, q0, iters=200)
                if ep <= R.POS_TOL and ea <= arm.tol and dm >= R.CLEAR:
                    first = (ri, wi, q)
                    break
            if first:
                break
        arm.lo[:], arm.hi[:] = lo0, hi0
        if first is None:
            print('  no first contact from this station', flush=True)
            continue
        unfold = PR.plan(m, d, arm, q_in, first[2], rng, iters=2500)
        if unfold is None:
            print('  YAM cannot unfold onto the cushion here', flush=True)
            continue
        break
    else:
        raise SystemExit('no station with a clear entry and a first contact')

    # sweep from the first contact: its strip both ways, then the neighbouring strips
    r0, w0, q_touch = first
    local = [rows[r0][w0:], rows[r0][:w0 + 1][::-1]]
    for ri in sorted([ri for ri in range(len(rows)) if ri != r0], key=lambda ri: abs(ri - r0)):
        row = rows[ri]
        if np.linalg.norm(row[-1][0] - local[-1][-1][0]) < np.linalg.norm(row[0][0] - local[-1][-1][0]):
            row = row[::-1]
        local.append(row)
    frames_s, clean_s, reached, missed = ST.sweep_with_station(m, d, arm, local, q_touch, side, budget=600,
                                                               plan_moves=True, n_seeds=6)
    print('sweep: %d / %d waypoints, missed %d' % (len(reached), n_wp, missed), flush=True)
    q_end = frames_s[-1] if frames_s else q_touch
    fold = PR.plan(m, d, arm, q_end, q_in, rng, iters=2500) or [q_end, q_in]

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
    add(unfold, CS.SPEED['approach'], 'unfold the YAM onto the cushion')
    marks.append((len(frames), 'YAM sweeps the cushion (outer arm fixed)'))
    for f, c in zip(frames_s, clean_s):
        frames.append({side: f}); clean.append(c)
    add(fold, CS.SPEED['approach'], 'fold the YAM')
    for lab, path in stages[::-1]:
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
    AE.export(m, d, arms, frames, tips, clean, out, FPS)
    report = dict(side=side, waypoints=n_wp, reached=len(reached), missed=missed, cushion_covered=covered,
                  frames=len(frames), seconds=len(frames) / FPS, min_clearance_mm=worst * 1000,
                  station_base=st['base'], compute_s=round(time.time() - t0))
    mj = json.load(open(os.path.join(out, 'anim_motion.json'), encoding='utf-8'))
    mj['marks'], mj['report'] = marks, report
    json.dump(mj, open(os.path.join(out, 'anim_motion.json'), 'w', encoding='utf-8'))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
