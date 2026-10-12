"""Run the cleaning pipeline end to end for one tool and one robot side.

    python -m clean.run --tool vac_wide --side R              # all stages
    python -m clean.run --tool vac_pipe --side R --from placement
    CLEAN_TOOL=vac_wide python -m clean.placement R           # single stages read the same setting

Stages: scene (traversable space), cabin, surfaces, cells, reachmap, placement, path, paint, heatsplat.
The tool preset is picked once (clean/config.py TOOLS) and every stage, the sim model and the collision spheres
read it. Results land in build/clean/ (and web/clean/ for the viewer); a summary line is printed per stage.
"""
import argparse
import os
import subprocess
import sys
import time

STAGES = ['scene', 'cabin', 'surfaces', 'cells', 'reachmap', 'placement', 'path', 'paint', 'heatsplat']
SIDED = {'placement', 'path', 'paint', 'heatsplat'}


def main():
    from clean.config import TOOLS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tool', default=os.environ.get('CLEAN_TOOL', 'vac_wide'), choices=sorted(TOOLS))
    ap.add_argument('--side', default='R', choices=['R', 'L'])
    ap.add_argument('--from', dest='start', default='cells', choices=STAGES,
                    help='first stage to run (scene / cabin / surfaces only change with a new scan)')
    ap.add_argument('--to', dest='stop', default='heatsplat', choices=STAGES)
    a = ap.parse_args()
    env = dict(os.environ, CLEAN_TOOL=a.tool)
    stages = STAGES[STAGES.index(a.start):STAGES.index(a.stop) + 1]
    t0 = time.time()
    for st in stages:
        cmd = [sys.executable, '-u', '-m', 'clean.' + st] + ([a.side] if st in SIDED else [])
        print('== %s (tool %s, side %s)' % (st, a.tool, a.side), flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode:
            sys.exit('stage %s failed (exit %d)' % (st, r.returncode))
    print('== done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
