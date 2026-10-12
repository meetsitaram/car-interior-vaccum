"""Heat map painted on the splat itself (no surface mesh, so no holes): the cabin's Gaussians, tinted by role.

Every Gaussian of the shareable rav41 splat inside the phase-1 cabin box gets a score from its distance to the
target cells the pipe can reach (yellow < TARGET_R, orange < BUFFER_R, red beyond), smoothed over neighbours with a
Gaussian (SIGMA), mapped through the red-orange-yellow ramp and blended with the Gaussian's own colour (TINT) so the
fabric texture still reads. The viewer shows this splat in surface-map mode, over the normal splat drawn see-through.

    python -m clean.heatsplat [R|L]   -> web/clean/ext_{front,mid,rear,roof}.spz, cabin_orig.spz, cabin_heat.spz
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from clean import cabin as CB
from clean import cells as CL
from clean.config import CONFIG, REPO, path
from clean.heatmap import BUFFER_R, SIGMA, TARGET_R, ramp

TINT = 0.7                 # 0 = original colours, 1 = flat heat colours


def first_clean(P, side='R', cfg=CONFIG):
    """Per Gaussian: first web frame (plan frame // paint.WEB_STEP) at which the nozzle footprint covers it while
    cleaning, -1 if never. Same footprint rule as clean.paint."""
    from clean import paint as PT
    from clean import robot as RB
    f = path('plan_%s_%s.json' % (cfg['run'], side))
    first = np.full(len(P), -1.0, np.float32)
    if not os.path.exists(f):
        return first
    plan = json.load(open(f))
    rob = RB.load(side=side)
    tree = cKDTree(P)
    r_fp = cfg['tool']['footprint'] / 2
    for k, (q, cl) in enumerate(zip(plan['frames'], plan['cleaning'])):
        if not cl:
            continue
        rob.set(np.array(q))
        tp, ta = rob.tool_pose()
        cand = tree.query_ball_point(tp + 0.5 * PT.REACH * ta, r_fp + PT.REACH)
        if not cand:
            continue
        cand = np.array(cand)
        v = P[cand] - tp
        along = v @ ta
        lateral = np.linalg.norm(v - along[:, None] * ta, axis=1)
        hit = cand[(lateral <= r_fp) & (along > -0.015) & (along < PT.REACH + 0.01)]
        new = hit[first[hit] < 0]
        first[new] = k // PT.WEB_STEP
    return first


def build(side='R', cfg=CONFIG, log=print):
    sys.path.insert(0, os.path.join(REPO, 'cad'))
    import spz
    M = np.array(json.load(open(os.path.join(REPO, 'assets', 'scans', cfg['scan'], 'params.json')))['scan_to_repo'])
    cab = CB.load(cfg=cfg)
    out_dir = os.path.join(REPO, 'web', 'clean')
    os.makedirs(out_dir, exist_ok=True)
    # split the web parts (SH0, plate painted out) into exterior (unchanged colours) and the cabin
    cabin_parts = []
    for name in ('front', 'mid', 'rear', 'roof'):
        p = spz.read(os.path.join(REPO, 'web', cfg['scan'], '%s_%s.spz' % (cfg['scan'], name)))
        Pp = p['xyz'] @ M[:3, :3].T + M[:3, 3]
        inn = CB.inside(Pp, cab)                              # cabin box (stops below the headliner, z < 1.5)
        spz.write(os.path.join(out_dir, 'ext_%s.spz' % name), spz.subset(p, ~inn))
        cabin_parts.append(spz.subset(p, inn))
    s = {k: (np.concatenate([c[k] for c in cabin_parts]) if isinstance(cabin_parts[0][k], np.ndarray) else cabin_parts[0][k])
         for k in cabin_parts[0]}
    s['n'] = len(s['xyz'])
    s['sh'] = None
    spz.write(os.path.join(out_dir, 'cabin_orig.spz'), s)
    P = s['xyz'] @ M[:3, :3].T + M[:3, 3]
    allc = CL.load(cfg)['cells']
    ids = set()
    for sd in ('R', 'L'):                                     # reachable cells of both arms (both front seats)
        f = path('placements_%s_%s.json' % (cfg['run'], sd))
        if os.path.exists(f):
            for sp_ in json.load(open(f))['spots']:
                ids |= set(sp_['cells'])
    tc = np.array([c['p'] for c in allc if c['id'] in ids] or [c['p'] for c in allc])
    d_t, _ = cKDTree(tc).query(P)
    score = np.where(d_t < TARGET_R, 0.15, np.where(d_t < BUFFER_R, 0.55, 1.0))
    # Gaussian smoothing of the score over neighbouring Gaussians (subsampled neighbourhoods keep it fast)
    tree = cKDTree(P)
    sm = score.copy()
    near = d_t < BUFFER_R + 3 * SIGMA                         # only the transition zone needs smoothing
    idx = np.nonzero(near)[0]
    for i, js in zip(idx, tree.query_ball_point(P[idx], 3 * SIGMA)):
        js = np.array(js[:200])
        w = np.exp(-np.sum((P[js] - P[i]) ** 2, 1) / (2 * SIGMA ** 2))
        sm[i] = (w * score[js]).sum() / w.sum()
    heat = ramp(sm) / 255.0
    orig = np.clip(0.5 + 0.282 * s['dc'], 0, 1)
    lum = orig.mean(1, keepdims=True)
    col = (1 - TINT) * orig + TINT * heat * (0.55 + 0.9 * lum)   # keep some shading from the original
    # restore data for the viewer: original colour per cabin Gaussian and the web frame the nozzle first covers it
    (np.clip(orig, 0, 1) * 255).round().astype(np.uint8).tofile(os.path.join(out_dir, 'cabin_orig_rgb.bin'))
    first_clean(P, side, cfg).tofile(os.path.join(out_dir, 'cabin_first.bin'))
    s['dc'] = (np.clip(col, 0, 1) - 0.5) / 0.282
    s['sh'] = None
    out = os.path.join(out_dir, 'cabin_heat.spz')
    spz.write(out, s)
    log('heat splat: %d Gaussians in the cabin (yellow %.1f %%, orange %.1f %%, red %.1f %%) -> %s (%.1f MB)' % (
        len(P), 100 * np.mean(sm <= 0.35), 100 * np.mean((sm > 0.35) & (sm <= 0.75)), 100 * np.mean(sm > 0.75), out,
        os.path.getsize(out) / 1e6))
    return out


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else 'R')
