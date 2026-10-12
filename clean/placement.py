"""Stage 5 + 6: carrier spots (hierarchical level 1) and manipulator IK per cell (level 2), for one robot side.

1. Sample carrier poses; keep those where the robot, manipulator folded in its rest posture, is clear of the car
   (whole robot outside the forbidden zone; the carrier's own margin is recorded: door-gap clearance).
2. Score each by the cells the reach map says the manipulator can serve from that base pose, with a bonus for the
   carrier's margin (keeps the boom centred between the doors).
3. Greedy cover with verification: take the best-scoring spot, run real IK (manipulator only, carrier held) with
   reach-map seeds on the cells it claims; the verified cells count as covered. Repeat until little is gained.

    python -m clean.placement [R|L]      -> build/clean/placements_<scan>_<side>.json + picture
"""
import json
import os
import sys
import time

import numpy as np

from clean import cells as CL
from clean import ik as IK
from clean import reachmap
from clean import robot as RB
from clean import scene
from clean.config import CONFIG, REPO, path

PATCHES = {'R': ('passenger_bottom', 'passenger_back'), 'L': ('driver_bottom', 'driver_back')}


def sample_carrier(rob, n, rng):
    lo, hi = rob.posture_bounds()
    return rng.uniform(lo[rob.carrier], hi[rob.carrier], (n, len(rob.carrier)))


def screen(rob, space, QC, log=print):
    """Folded-robot feasibility per carrier sample: (ok, carrier margin, base positions, base rotations)."""
    z = CONFIG['zones']
    carrier_sph = ~rob.stip & ~np.array([rob._under(b, rob.base_body) for b in rob.sphere_bodies()])
    ok = np.zeros(len(QC), bool)
    marg = np.zeros(len(QC))
    BP, BR = np.zeros((len(QC), 3)), np.zeros((len(QC), 3, 3))
    for k, qc in enumerate(QC):
        rob.set(rob.rest_q(qc))
        link, tipm, d = rob.clearance(space)
        ok[k] = link >= z['forbidden_link'] and tipm >= z['forbidden_tip']
        marg[k] = d[carrier_sph].min()
        BP[k], BR[k] = rob.base_pose()
    return ok, marg, BP, BR


def placements(side='R', n_samples=30000, max_spots=4, min_gain=0.04, max_rejects=6, nudge=True, max_nudges=4,
               cfg=CONFIG, log=print):
    t0 = time.time()
    rng = np.random.default_rng(1)
    rob = RB.load(side=side)
    space = scene.load(cfg=cfg)
    rm = reachmap.load()
    data = CL.load(cfg)
    cells = [c for c in data['cells'] if c['patch'] in PATCHES[side]]
    byid_c = {c['id']: c for c in cells}
    Pc = np.array([c['p'] for c in cells]) + cfg['tool']['standoff'] * np.array([c['n'] for c in cells])
    Ac = -np.array([c['n'] for c in cells])
    QC = sample_carrier(rob, n_samples, rng)
    ok, marg, BP, BR = screen(rob, space, QC)
    idx = np.nonzero(ok & (marg >= cfg['min_carrier_margin']))[0]
    log('%d / %d carrier samples clear with the manipulator folded (%.0f s)' % (len(idx), n_samples, time.time() - t0))
    # reach-map score per feasible spot
    reach = np.zeros((len(idx), len(cells)), bool)
    seeds = np.full((len(idx), len(cells)), -1)
    for r, k in enumerate(idx):
        Pb = (Pc - BP[k]) @ BR[k]
        Ab = Ac @ BR[k]
        reach[r], seeds[r], _ = rm.query_fast(Pb, Ab)
    bonus = 1 + 0.5 * np.clip(marg[idx], 0, 0.15) / 0.15
    log('reach-map scoring done (%.0f s): best spot claims %d / %d cells' % (time.time() - t0, reach.sum(1).max(),
                                                                            len(cells)))
    covered = np.zeros(len(cells), bool)
    spots, tried, rejects = [], set(), 0
    while len(spots) < max_spots and rejects < max_rejects:
        gain = (reach & ~covered).sum(1) * bonus
        gain[list(tried)] = -1
        r = int(np.argmax(gain))
        if gain[r] <= min_gain * len(cells):
            break
        tried.add(r)
        k = idx[r]
        todo = np.nonzero(reach[r] & ~covered)[0]
        sols = {}
        prev = None
        order = todo[np.lexsort((Pc[todo, 0], Pc[todo, 1]))]
        for ci in order:
            sd = [rm.seeds[seeds[r, ci]]] if seeds[r, ci] >= 0 else []
            if prev is not None:
                sd = [prev] + sd                              # warm start from the neighbour: smooth paths later
            s = IK.solve_cell(rob, space, cells[ci], QC[k], sd, rng, cfg, n_keep=2, n_tries=4)
            if s:
                sols[int(ci)] = s
                prev = s[0]['q'][rob.manip]
        got = np.array(sorted(sols), int)
        log('spot %d: carrier margin %.0f mm, map claims %d new cells, IK verified %d (%.0f s)' % (
            len(spots) + 1, marg[k] * 1000, len(todo), len(got), time.time() - t0))
        if len(got) < min_gain * len(cells):
            rejects += 1
            continue
        covered[got] = True
        spots.append(dict(q_carrier=QC[k].tolist(), base=BP[k].tolist(), carrier_margin=float(marg[k]),
                          cells=[cells[ci]['id'] for ci in got],
                          ik={str(cells[ci]['id']): [dict(q=s['q'].tolist(), link=s['link'], tip=s['tip'])
                                                    for s in sols[ci]] for ci in got}))
        if covered.all():
            break
    # level 3: carrier nudges for cells no spot reaches. From the nearest spot, let the carrier move a little
    # (IK over all joints); keep the carrier >= min_carrier_margin; group solutions with similar carrier poses into
    # nudge spots, then re-verify each nudge spot's cells with the carrier held, like any spot.
    if spots and nudge:
        carrier_sph = ~rob.stip & ~np.array([rob._under(b, rob.base_body) for b in rob.sphere_bodies()])
        groups = []
        for ci in np.nonzero(~covered)[0]:
            near = min(spots, key=lambda s_: np.linalg.norm(np.array(s_['base']) - Pc[ci]))
            sid = min(near['ik'], key=lambda c: np.linalg.norm(np.array(byid_c[int(c)]['p']) - Pc[ci]))
            q0 = np.array(near['ik'][sid][0]['q'])
            r = IK.solve_cell_nudge(rob, space, cells[ci], q0, cfg)
            if not r['ok'] or r['carrier_moved'] > 0.12:
                continue
            rob.set(rob.rest_q(r['q'][rob.carrier]))
            link, tipm, d = rob.clearance(space)
            if link < cfg['zones']['forbidden_link'] or d[carrier_sph].min() < cfg['min_carrier_margin']:
                continue
            qc = r['q'][rob.carrier]
            for g_ in groups:
                if np.max(np.abs(g_['qc'] - qc)) < 0.04:
                    g_['cells'].append(ci)
                    break
            else:
                groups.append(dict(qc=qc, cells=[ci]))
        for g_ in sorted(groups, key=lambda g: -len(g['cells']))[:max_nudges]:
            rob.set(rob.rest_q(g_['qc']))
            _, _, d = rob.clearance(space)
            sols = {}
            for ci in [c for c in np.nonzero(~covered)[0]]:
                if np.linalg.norm(Pc[ci] - Pc[g_['cells'][0]]) > 0.25:
                    continue
                s_ = IK.solve_cell(rob, space, cells[ci], g_['qc'], [], rng, cfg, n_keep=2, n_tries=4)
                if s_:
                    sols[int(ci)] = s_
            if not sols:
                continue
            got = np.array(sorted(sols), int)
            covered[got] = True
            bp, _ = rob.base_pose()
            spots.append(dict(q_carrier=g_['qc'].tolist(), base=bp.tolist(), carrier_margin=float(d[carrier_sph].min()),
                              nudge=True, cells=[cells[ci]['id'] for ci in got],
                              ik={str(cells[ci]['id']): [dict(q=s['q'].tolist(), link=s['link'], tip=s['tip'])
                                                        for s in sols[ci]] for ci in got}))
            log('nudge spot: carrier moved <= 0.12, %d cells (%.0f s)' % (len(got), time.time() - t0))
    by_patch = {}
    for c, cv in zip(cells, covered):
        a = by_patch.setdefault(c['patch'], [0, 0])
        a[0] += int(cv)
        a[1] += 1
    out = dict(side=side, scan=cfg['scan'], spots=spots, n_cells=len(cells), covered=int(covered.sum()),
               by_patch=by_patch, unreached=[cells[i]['id'] for i in np.nonzero(~covered)[0]],
               seconds=round(time.time() - t0))
    f = path('placements_%s_%s.json' % (cfg['run'], side))
    json.dump(out, open(f, 'w'))
    log('covered %d / %d cells from %d spots: %s -> %s' % (out['covered'], len(cells), len(spots),
                                                          {k: '%d/%d' % tuple(v) for k, v in by_patch.items()}, f))
    return out


def picture(out, cfg=CONFIG):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = CL.load(cfg)
    byid = {c['id']: c for c in data['cells']}
    pal = ['#2f7de1', '#e8833a', '#3aa776', '#b05cc8']
    fig = plt.figure(figsize=(18, 8))
    for k, (el, az) in enumerate([(30, -55), (88, -90)]):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        for si, s in enumerate(out['spots']):
            P = np.array([byid[c]['p'] for c in s['cells']])
            ax.scatter(*P.T, s=14, c=pal[si % 4], label='spot %d (%d cells)' % (si + 1, len(s['cells'])))
            ax.scatter(*np.array(s['base']), s=80, marker='^', c=pal[si % 4], edgecolors='k')
        if out['unreached']:
            P = np.array([byid[c]['p'] for c in out['unreached']])
            ax.scatter(*P.T, s=14, c='#9aa0a8', label='not reached (%d)' % len(P))
        ax.set_box_aspect((1.2, 1.4, 1.0))
        ax.view_init(el, az)
        ax.legend(loc='upper left')
    fig.suptitle('Carrier spots and the cells each serves (%s side): %d / %d cells' % (out['side'], out['covered'],
                                                                                       out['n_cells']))
    f = os.path.join(REPO, 'build', 'shots', 'clean_placements_%s.png' % out['side'])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    plt.tight_layout()
    plt.savefig(f, dpi=65)
    print('saved', f)


if __name__ == '__main__':
    picture(placements(sys.argv[1] if len(sys.argv) > 1 else 'R'))
