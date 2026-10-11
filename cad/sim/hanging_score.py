"""YAM-only cushion coverage from the clear hanging stations (build/hanging_stations.json).

For one station per (height, offset), every sweep waypoint is checked in parallel: with the outer arm locked,
can the YAM alone put the brush flat on it (shell + pad rules)? Writes build/hanging_stations_scored.json.

    python cad/sim/hanging_score.py
"""
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def main():
    import cushion as CU
    import cushion_down as CD
    import cushion_sweep as CS
    import export_mjcf as EX
    import reach as R
    import scanshell
    t = time.time()
    src = sys.argv[1] if len(sys.argv) > 1 else 'hanging_stations.json'
    sts = json.load(open(os.path.join(EX.REPO, 'build', src)))
    m, d, arms = R.load()
    arm = arms['R']
    arm.set_tool(CS.TOOL)
    rows = CS.strips(CU.cushion_cells(scanshell.scan_points('car_1'), 'R'))
    pts = [(R.contact_point({'R': arm}, p, n).tolist(), n.tolist()) for row in rows for p, n in row]
    jobs = [(si, s['q'], 'R', p, n) for si, s in enumerate(sts) for p, n in pts]
    with mp.Pool(mp.cpu_count() - 2, initializer=CD._init) as pool:
        res = pool.map(CD._pair, jobs, chunksize=4)
    cnt = [0] * len(sts)
    for si, ok in res:
        cnt[si] += ok
    for s, c in zip(sts, cnt):
        s['reach'] = c
    sts.sort(key=lambda s: -s['reach'])
    for s in sts:
        print('base %s: YAM alone reaches %d / %d cushion points' % (
            [round(v, 2) for v in s.get('base', [s.get('h'), s.get('dx')])], s['reach'], len(pts)))
    json.dump(sts, open(os.path.join(EX.REPO, 'build', src.replace('.json', '_scored.json')), 'w'))
    print('%.0f s' % (time.time() - t))


if __name__ == '__main__':
    main()
