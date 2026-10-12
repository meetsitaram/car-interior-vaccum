"""Stage 7: the cleaning path for one robot side, from the placements (spots + IK solution sets per cell).

Per spot, per patch: boustrophedon over the cell grid (rows along the patch's v axis, alternating direction). A
dynamic program picks one IK solution per cell so joint motion between consecutive cells is smallest. Between
consecutive cells:
  - adjacent and the joint-space interpolation stays clear (every sample checked against the traversable space):
    a cleaning move;
  - otherwise lift LIFT along the normal, move in joint space (straight if clear, else RRT-Connect), lower.
Between spots: fold the manipulator to its rest posture, move the carrier, unfold. Timing from CONFIG speeds.

    python -m clean.path [R|L]        -> build/clean/plan_<scan>_<side>.json
"""
import json
import sys
import time

import numpy as np

from clean import cells as CL
from clean import ik as IK
from clean import robot as RB
from clean import scene
from clean.config import CONFIG, path

LIFT = 0.03
FPS = 30
CHECK_STEP = 0.005         # rad / m between collision-checked samples (no thin edge can hide between two)


class Checker:
    def __init__(self, rob, space, cfg=CONFIG, lift_margin=None):
        self.rob, self.space, self.z = rob, space, cfg['zones']

    def state_ok(self, q, tip_ok=True):
        self.rob.set(q)
        link, tipm, _ = self.rob.clearance(self.space)
        return link >= self.z['forbidden_link'] and (tipm >= self.z['forbidden_tip'] if tip_ok else True)

    def segment_ok(self, a, b):
        n = max(2, int(np.ceil(np.max(np.abs(b - a)) / CHECK_STEP)) + 1)
        return all(self.state_ok(a + (b - a) * t) for t in np.linspace(0, 1, n)[1:])

    def margin(self, q):
        self.rob.set(q)
        return self.rob.clearance(self.space)[:2]


def rrt_connect(chk, a, b, lo, hi, free, rng, iters=3000, step=0.15):
    """Joint-space RRT-Connect over the joints in `free`; others held at a's values."""
    if chk.segment_ok(a, b):
        return [a, b]
    T = [[a], [b]]
    par = [[-1], [-1]]

    def extend(k, x):
        nodes = np.array(T[k])
        i = int(np.argmin(np.max(np.abs(nodes - x), axis=1)))
        d = x - nodes[i]
        s = np.max(np.abs(d))
        y = nodes[i] + (d if s <= step else d * step / s)
        if chk.segment_ok(nodes[i], y):
            T[k].append(y)
            par[k].append(i)
            return len(T[k]) - 1
        return None

    for it in range(iters):
        x = a.copy()
        x[free] = rng.uniform(lo[free], hi[free])
        k = it % 2
        j = extend(k, x)
        if j is None:
            continue
        y = T[k][j]
        # connect the other tree toward y
        while True:
            j2 = extend(1 - k, y)
            if j2 is None:
                break
            if np.max(np.abs(T[1 - k][j2] - y)) < 1e-6:
                pa, pb = [], []
                i = j
                while i >= 0:
                    pa.append(T[k][i]); i = par[k][i]
                i = j2
                while i >= 0:
                    pb.append(T[1 - k][i]); i = par[1 - k][i]
                p = pa[::-1] + pb
                return shortcut(chk, p if k == 0 else p[::-1], rng)
    return None


def shortcut(chk, p, rng, n=60):
    p = list(p)
    for _ in range(n):
        if len(p) < 3:
            break
        i, j = sorted(rng.choice(len(p), 2, replace=False))
        if j - i > 1 and chk.segment_ok(p[i], p[j]):
            p = p[:i + 1] + p[j:]
    return p


def boustrophedon(cells):
    rows = {}
    for c in cells:
        rows.setdefault(c['row'], []).append(c)
    order = []
    for k, r in enumerate(sorted(rows)):
        order += sorted(rows[r], key=lambda c: c['col'], reverse=bool(k % 2))
    return order


def pick_solutions(order, ik, manip):
    """Viterbi over IK solution sets: minimise the summed max-joint change between consecutive cells."""
    S = [ik[str(c['id'])] for c in order]
    cost = [np.zeros(len(S[0]))]
    back = []
    for k in range(1, len(S)):
        prev = np.array([s['q'] for s in S[k - 1]])[:, manip]
        cur = np.array([s['q'] for s in S[k]])[:, manip]
        d = np.max(np.abs(cur[:, None, :] - prev[None, :, :]), axis=2) + cost[-1][None, :]
        back.append(np.argmin(d, axis=1))
        cost.append(d.min(axis=1))
    j = int(np.argmin(cost[-1]))
    pick = [j]
    for b in back[::-1]:
        j = int(b[j])
        pick.append(j)
    pick = pick[::-1]
    return [np.array(S[k][pick[k]]['q']) for k in range(len(S))]


def densify(qs, speed, fps=FPS):
    out = []
    for a, b in zip(qs[:-1], qs[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / speed * fps)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return out


def plan(side='R', cfg=CONFIG, log=print):
    """Every segment added to the trajectory is collision-checked (no unchecked fallbacks). A cell that cannot be
    reached safely is skipped and reported; a spot whose carrier move fails is dropped; the exit retraces the
    checked carrier moves in reverse."""
    t0 = time.time()
    rng = np.random.default_rng(2)
    rob = RB.load(side=side)
    space = scene.load(cfg=cfg)
    chk = Checker(rob, space, cfg)
    pl = json.load(open(path('placements_%s_%s.json' % (cfg['run'], side))))
    byid = {c['id']: c for c in CL.load(cfg)['cells']}
    lo, hi = rob.posture_bounds()
    sp = cfg['speeds']
    frames, cleaning, cell_of, marks = [], [], [], []
    stats = dict(clean_moves=0, lifts=0, rrt=0, continued=0, skipped_cells=0, dropped_spots=0)
    skipped, trail, done_q = [], [], {}
    last_cell = None                                 # the cell the pipe rests on between patches                          # trail: checked carrier-level moves since park (for the exit)

    def add(qs, speed, clean=False, cid=-1):
        f = densify(qs, speed)
        frames.extend(f)
        cleaning.extend([clean] * len(f))
        cell_of.extend([cid] * len(f))

    def plan_seg(a, b, free, iters=3000):
        p = rrt_connect(chk, a, b, lo, hi, free, rng, iters=iters)
        if p is not None and len(p) > 2:
            stats['rrt'] += 1
        return p

    def lifted(q, c, h=LIFT):
        r = IK.solve(rob, space, np.array(c['p']) + h * np.array(c['n']), c['n'], q, rob.manip, cfg, iters=60)
        return r['q'] if r['ok'] else None

    def walk(a, ca, cb, steps=4):
        """Move between neighbouring cells in small IK steps along the straight line on the surface."""
        pa, pb = np.array(ca['p']), np.array(cb['p'])
        na, nb = np.array(ca['n']), np.array(cb['n'])
        out, q = [a], a
        for t in np.linspace(0, 1, steps + 1)[1:]:
            n = (1 - t) * na + t * nb
            r = IK.solve(rob, space, (1 - t) * pa + t * pb, n / np.linalg.norm(n), q, rob.manip, cfg, iters=30)
            if not r['ok'] or np.max(np.abs(r['q'] - q)) > 0.25 or not chk.segment_ok(q, r['q']):
                return None
            q = r['q']
            out.append(q)
        return out

    def hop(a, b, ca, cb):
        """Lift off a, move, set down on b: all checked. Tries a 3 cm retreat, then a higher 7 cm one (more open
        space for the move). Returns the joint path or None."""
        for h in (LIFT, 0.07):
            ua = lifted(a, ca, h) if ca is not None else a
            if ua is None:
                ua = a                    # no straight lift from this posture: plan out from the (checked) pose itself
            ub = lifted(b, cb, h)
            if ub is None:
                continue
            if not (chk.segment_ok(a, ua) and chk.segment_ok(ub, b)):
                continue
            mid = plan_seg(ua, ub, rob.manip, iters=5000)
            if mid is not None:
                return [a] + mid + [b]
            # fallback: through the folded posture (clear by construction at every carrier spot), so one failed
            # search cannot strand the rest of a patch
            rest = rob.rest_q(a[rob.carrier])
            m1 = plan_seg(ua, rest, rob.manip, iters=3000)
            m2 = plan_seg(rest, ub, rob.manip, iters=3000) if m1 is not None else None
            if m2 is not None:
                stats['via_rest'] = stats.get('via_rest', 0) + 1
                return [a] + m1 + m2[1:] + [b]
        return None

    # ---- entry
    first = pl['spots'][0]
    q_park = rob.park_q()
    frames.append(q_park); cleaning.append(False); cell_of.append(-1)
    marks.append((0, 'parked outside the car, manipulator folded'))
    prev = q_park
    wps = rob.entry_waypoints(rob.rest_q(np.array(first['q_carrier'])))
    steps = rob.cfg.get('entry_sequence', [])
    i = 0
    while i < len(wps):
        label, qw = wps[i]
        seg = plan_seg(prev, qw, rob.carrier, iters=1500)
        nxt_ok = seg is not None and (i + 1 >= len(wps) or chk.segment_ok(qw, wps[i + 1][1]))
        if not nxt_ok and i < len(steps) and 'search' in steps[i]:
            # try other values of the search joint for this step (nearest to the goal first); later steps keep it
            j = rob.names.index(steps[i]['search'].replace('{s}', side))
            for v in sorted(np.linspace(lo[j], hi[j], 31), key=lambda v: abs(v - qw[j])):
                cand = [(l, q.copy()) for l, q in wps]
                jn = steps[i]['search']
                for k in range(i, len(cand) - 1):
                    if k > i and k < len(steps) and (jn in steps[k].get('goal', []) or jn in steps[k].get('set', {})):
                        break                                 # a later step moves this joint to its own value
                    cand[k][1][j] = v
                s1 = plan_seg(prev, cand[i][1], rob.carrier, iters=400)
                if s1 is not None and chk.segment_ok(cand[i][1], cand[i + 1][1]):
                    wps, seg, nxt_ok = cand, s1, True
                    log('entry: %s at %s = %.2f' % (label, rob.names[j], v))
                    break
        if seg is None:
            seg = plan_seg(prev, qw, rob.carrier, iters=6000)
        if seg is None:
            raise SystemExit('entry blocked at: ' + label)
        marks.append((len(frames), label))
        add(seg, sp['transit'])
        trail.append(seg)
        prev = wps[i][1]
        i += 1
    interior_frame = len(frames)
    marks.append((len(frames), 'inside: the carrier holds still from here'))
    q_cur = prev
    # ---- spots
    for si, spot in enumerate(pl['spots']):
        q_rest = rob.rest_q(np.array(spot['q_carrier']))
        if si > 0:
            fold = rob.rest_q(q_cur[rob.carrier])
            p1 = plan_seg(q_cur, fold, rob.manip)
            p2 = plan_seg(fold, q_rest, rob.carrier, iters=6000) if p1 is not None else None
            if p1 is None or p2 is None:
                stats['dropped_spots'] += 1
                skipped += spot['cells']
                log('spot %d dropped: no checked carrier move' % (si + 1))
                continue
            marks.append((len(frames), 'spot %d: fold, move the carrier' % (si + 1)))
            add(p1, sp['approach'])
            add(p2, sp['transit'])
            trail.append(p2)
            q_cur, last_cell = q_rest, None
        cells = [byid[i] for i in spot['cells']]
        for patch in sorted({c['patch'] for c in cells}):
            order = boustrophedon([c for c in cells if c['patch'] == patch])
            qs = pick_solutions(order, spot['ik'], rob.manip)
            marks.append((len(frames), 'clean %s (%d cells)' % (patch.replace('_', ' '), len(order))))
            at, at_cell = q_cur, last_cell           # where the arm is (on the previous patch's last cell, or folded)
            for k, cb in enumerate(order):
                b = qs[k]
                if at_cell is not None and cb['id'] in at_cell['nbr']:
                    r = IK.solve(rob, space, cb['p'], cb['n'], at, rob.manip, cfg, iters=40)
                    if r['ok'] and np.max(np.abs(r['q'] - at)) < 0.5:
                        b = r['q']
                        stats['continued'] += 1
                    dist = np.linalg.norm(np.array(cb['p']) - np.array(at_cell['p']))
                    if np.max(np.abs(b - at)) < 0.5 and chk.segment_ok(at, b):
                        n = max(1, int(np.ceil(dist / sp['clean'] * FPS)))
                        f = [at + (b - at) * t for t in np.linspace(0, 1, n + 1)[1:]]
                        frames.extend(f); cleaning.extend([True] * len(f)); cell_of.extend([cb['id']] * len(f))
                        stats['clean_moves'] += 1
                        at, at_cell = b, cb
                        done_q[cb['id']] = at
                        continue
                    w = walk(at, at_cell, cb)
                    if w is not None:                     # Cartesian sub-steps along the surface, still cleaning
                        n = max(1, int(np.ceil(dist / sp['clean'] * FPS / (len(w) - 1))))
                        for qa, qb in zip(w[:-1], w[1:]):
                            f = [qa + (qb - qa) * t for t in np.linspace(0, 1, n + 1)[1:]]
                            frames.extend(f); cleaning.extend([True] * len(f)); cell_of.extend([cb['id']] * len(f))
                        stats['walked'] = stats.get('walked', 0) + 1
                        at, at_cell = w[-1], cb
                        done_q[cb['id']] = at
                        continue
                p = hop(at, b, at_cell, cb)
                if p is None and not np.allclose(b, qs[k]):
                    p = hop(at, qs[k], at_cell, cb)
                    b = qs[k]
                if p is None:
                    stats['skipped_cells'] += 1
                    skipped.append(cb['id'])
                    continue
                stats['lifts'] += 1
                add(p, sp['approach'])
                frames.append(b); cleaning.append(True); cell_of.append(cb['id'])
                at, at_cell = b, cb
                done_q[cb['id']] = at
            # repair pass: retry each cell skipped in this patch from a cleaned neighbour (similar posture): hop to
            # the neighbour, then walk across to the skipped cell along the surface
            for cid in [c for c in list(skipped) if byid[c]['patch'] == patch and c in spot['cells']]:
                cb = byid[cid]
                for nb in [n for n in cb['nbr'] if n in done_q]:
                    w = walk(done_q[nb], byid[nb], cb)
                    if w is None:
                        continue
                    p = hop(at, done_q[nb], at_cell, byid[nb]) if at_cell is not None and at_cell['id'] != nb else [at]
                    if p is None:
                        continue
                    add(p, sp['approach'])
                    for qa, qb in zip(w[:-1], w[1:]):
                        f = [qa + (qb - qa) * t for t in np.linspace(0, 1, 8)[1:]]
                        frames.extend(f); cleaning.extend([True] * len(f)); cell_of.extend([cid] * len(f))
                    at, at_cell = w[-1], cb
                    done_q[cid] = at
                    skipped.remove(cid)
                    stats['skipped_cells'] -= 1
                    stats['repaired'] = stats.get('repaired', 0) + 1
                    break
            q_cur, last_cell = at, at_cell
            log('spot %d %s: %d cells, %s (%.0f s)' % (si + 1, patch, len(order), stats, time.time() - t0))
    # ---- exit: fold, then retrace the checked carrier moves in reverse
    fold = rob.rest_q(q_cur[rob.carrier])
    p = plan_seg(q_cur, fold, rob.manip, iters=6000)
    if p is None:
        raise SystemExit('cannot fold the manipulator at the end')
    marks.append((len(frames), 'fold the manipulator'))
    add(p, sp['approach'])
    exit_frame = len(frames)
    marks.append((len(frames), 'leave: retrace the way in'))
    for seg in reversed(trail):
        add(seg[::-1], sp['transit'])
    marks.append((len(frames) - 1, 'parked: seat cleaned'))
    # verify every frame against the traversable space
    worst_link, worst_tip = 1.0, 1.0
    for q in frames:
        l, t = chk.margin(q)
        worst_link, worst_tip = min(worst_link, l), min(worst_tip, t)
    out = dict(side=side, scan=cfg['scan'], fps=FPS, joints=rob.names, frames=[q.round(5).tolist() for q in frames],
               cleaning=cleaning, cell=cell_of, marks=marks, stats=stats, interior_frame=interior_frame,
               exit_frame=exit_frame, skipped=skipped,
               min_link_mm=round(worst_link * 1000, 1), min_tip_mm=round(worst_tip * 1000, 1),
               seconds=round(len(frames) / FPS, 1), compute_s=round(time.time() - t0))
    f = path('plan_%s_%s.json' % (cfg['run'], side))
    json.dump(out, open(f, 'w'))
    log('plan: %d frames (%.0f s of motion), %s, closest link %.1f mm, pipe mouth %.1f mm -> %s' % (
        len(frames), out['seconds'], stats, out['min_link_mm'], out['min_tip_mm'], f))
    return out


if __name__ == '__main__':
    plan(sys.argv[1] if len(sys.argv) > 1 else 'R')
