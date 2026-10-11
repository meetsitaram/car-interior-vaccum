"""Station + both arms in the rav41 scene: right arm at the cushion station (outer arm locked, the YAM brushing the
front passenger cushion), left arm parked; every pose shell-checked against the rav41 cloud (rav41_cloud.py).
Exports web/rav41/station_rav41.glb: station blue, YAM arms yellow (nodes frame / arm_* / actuator_* / yam_* /
tool_*; metres, Z up).

    python cad/sim/rav41_station.py
"""
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

# YAM used the way I2RT poses it: upper arm leaning back from the base (joint2 well short of folding over the top),
# elbow bent, forearm reaching forward to the work. joint index within the YAM -> (lo, hi) rad
YAM_POSTURE = {1: (0.0, 1.75), 2: (0.25, 2.6)}
TIME_CAP = 1500                                   # s for collecting candidate poses
REFINE = 24                                       # local moves of the outer arm to centre it in the door gap

# the user's colours for this scene: station blue, YAM arms yellow
COL = {'frame': [28, 78, 168, 255], 'arm': [36, 104, 214, 255], 'actuator': [18, 52, 120, 255],
       'yam': [246, 196, 18, 255], 'tool': [70, 74, 82, 255]}


def main():
    import cushion as CU
    import cushion_station as ST
    import cushion_sweep as CS
    import export_mjcf as EX
    import export_web as EW
    import reach as R
    import scanshell
    import trimesh
    NB = 7
    m, d, arms = R.load()
    shell = scanshell.ScanShell(m, 'rav41', arms, clear=R.CLEAR)
    for a in arms.values():
        a.scan = shell
    arm = arms['R']
    arm.set_tool(CS.TOOL)
    R.park(m, d, arms)
    mujoco.mj_forward(m, d)
    cells = CU.cushion_cells(scanshell.scan_points('rav41'), 'R', box=dict(x=(-0.55, 0.60), y=(-0.72, -0.12)), h=(0.45, 0.82))
    P = np.array([c['p'] for c in cells])
    print('rav41 cushion: %d cells, x %.2f..%.2f y %.2f..%.2f z %.2f' % (
        len(cells), P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), np.median(P[:, 2])), flush=True)
    order = np.argsort(np.linalg.norm(P[:, :2] - P[:, :2].mean(0), axis=1))
    sts = json.load(open(os.path.join(EX.REPO, 'build', 'side_stations_scored.json')))
    rng = np.random.default_rng(3)
    best = None
    import time
    t0 = time.time()
    for j, (lo, hi) in YAM_POSTURE.items():
        arm.lo[NB + j], arm.hi[NB + j] = max(arm.lo[NB + j], lo), min(arm.hi[NB + j], hi)
    span = arm.hi - arm.lo
    outer = [e for e in shell.pts['R'] if not m.body(e[1]).name.startswith('R_') and e[0] not in (arm.pad, arm.shaft)]
    tree = shell.tree

    def door_gap(q):
        """Clearance of the outer arm (carriage .. tilt, not the YAM or tool): overall, and split by whether the
        nearest scan point is ahead of (front door side) or behind (rear door side) the arm point."""
        d.qpos[arm.qadr] = q
        mujoco.mj_fwdPosition(m, d)
        W = np.vstack([lp @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, b_, lp, off in outer])
        off = np.concatenate([np.full(len(lp), o) for g, b_, lp, o in outer])
        dist, idx = tree.query(W, distance_upper_bound=0.8)
        dist = dist + off
        ok = np.isfinite(dist)
        ahead = np.zeros(len(W), bool)
        ahead[ok] = tree.data[idx[ok], 0] > W[ok, 0]
        fr = dist[ok & ahead].min() if (ok & ahead).any() else 0.8
        rr = dist[ok & ~ahead].min() if (ok & ~ahead).any() else 0.8
        return min(fr, rr), fr, rr

    def valid(q0, pc, n):
        q, ep, ea, dm = R.ik(m, d, arm, pc, n, q0, iters=300)
        return (q, dm) if ep <= R.POS_TOL and ea <= arm.tol and dm >= R.CLEAR else (None, dm)

    cands = []
    targets = [(ci, R.contact_point({'R': arm}, cells[ci]['p'], cells[ci]['n'])) for ci in order[:4]]
    k = 0
    while time.time() - t0 < TIME_CAP and len(cands) < 30:
        st = sts[k % 6]
        ci, pc = targets[(k // 6) % len(targets)]
        k += 1
        q0 = np.array(st['q'])
        q0[:NB] = np.clip(q0[:NB] + rng.uniform(-0.06, 0.06, NB) * span[:NB], arm.lo[:NB], arm.hi[:NB])
        q0[NB:] = rng.uniform(arm.lo[NB:], arm.hi[NB:])
        q, dm = valid(q0, pc, cells[ci]['n'])
        if q is not None:
            g = door_gap(q)
            cands.append((g[0], q, dm, st['base'], ci))
            print('candidate %d (try %d): outer-arm clearance %.0f mm (front %.0f / rear %.0f), YAM j2 %.2f j3 %.2f' % (
                len(cands), k, g[0] * 1000, g[1] * 1000, g[2] * 1000, q[NB + 1], q[NB + 2]), flush=True)
    if not cands:
        raise SystemExit('no shell-clear cushion pose with the I2RT posture after %d tries' % k)
    cands.sort(key=lambda c: -c[0])
    gbest, q, dm, base, ci = cands[0]
    pc, n = dict(targets)[ci], cells[ci]['n']
    # centre the outer arm in the door gap: nudge one outer joint at a time (held there), let the IK re-solve the rest
    steps = {0: 0.03, 2: 0.04, 3: 0.03, 4: 0.03, 5: 0.03, 6: 0.06}
    lo0, hi0 = arm.lo.copy(), arm.hi.copy()
    for it in range(REFINE):
        j = list(steps)[it % len(steps)]
        for sgn in (1, -1):
            v = np.clip(q[j] + sgn * steps[j], lo0[j], hi0[j])
            arm.lo[j] = arm.hi[j] = v
            q1 = q.copy(); q1[j] = v
            qn, dmn = valid(q1, pc, n)
            arm.lo[:], arm.hi[:] = lo0, hi0
            if qn is not None:
                g = door_gap(qn)
                if g[0] > gbest + 0.002:
                    gbest, q, dm = g[0], qn, dmn
                    print('refine %d: joint %d %+.2f -> outer-arm clearance %.0f mm (front %.0f / rear %.0f)' % (
                        it, j, sgn * steps[j], g[0] * 1000, g[1] * 1000, g[2] * 1000), flush=True)
                    break
    best = (q, dm, base, ci)
    gap = door_gap(q)
    q, dm, base, ci = best
    d.qpos[arm.qadr] = q
    mujoco.mj_forward(m, d)
    clear = {s: R.shell_contacts(m, d, a)[0] for s, a in arms.items()}
    print('right arm: seeded from station %s, cushion cell %d, clearance %.1f mm (outer arm %.0f mm: front %.0f / rear %.0f), '
          'YAM %s; left arm parked, clearance %.1f mm' % ([round(v, 2) for v in base], ci, clear['R'] * 1000, gap[0] * 1000,
                                                       gap[1] * 1000, gap[2] * 1000, np.round(q[NB:], 2), clear['L'] * 1000))

    scene = trimesh.Scene()
    groups = {}
    for g in range(m.ngeom):
        nm, body = m.geom(g).name, m.body(m.geom_bodyid[g]).name
        if nm.startswith('scan_') or nm == 'floor':
            continue
        if m.geom_group[g] == 2:
            key = 'frame'
        elif body.endswith(('_L', '_R')) or body.startswith(('L_', 'R_')):
            side = 'L' if body.endswith('_L') or body.startswith('L_') else 'R'
            if m.geom_group[g] == 3 or nm.startswith('shaft'):
                key = 'tool_' + side
            elif body.startswith(side + '_'):
                key = 'yam_' + side
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                key = 'actuator_' + side
            else:
                key = 'arm_' + side
        else:
            continue
        mesh = EW.geom_mesh(m, d, g)
        if mesh is not None:
            groups.setdefault(key, []).append(mesh)
    for key, ms in groups.items():
        scene.add_geometry(EW.colored(ms, COL[key.split('_')[0]]), node_name=key, geom_name=key)
    out = os.path.join(EX.REPO, 'web', 'rav41', 'station_rav41.glb')
    scene.export(out)
    rep = dict(station_base=base, clearance_mm={s: round(v * 1000, 1) for s, v in clear.items()},
               outer_arm_mm=dict(min=round(gap[0] * 1000), front=round(gap[1] * 1000), rear=round(gap[2] * 1000)),
               yam_q=q[NB:].tolist(), candidates=len(cands),
               cushion_cells=len(cells), tip=d.site_xpos[arm.site].tolist(), q_R=q.tolist())
    json.dump(rep, open(os.path.join(EX.REPO, 'build', 'rav41_station.json'), 'w'), indent=1)
    print(out, round(os.path.getsize(out) / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
