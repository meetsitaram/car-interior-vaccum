"""Planner settings in one place (metres, radians, seconds). Plain Python: no YAML dependency."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(REPO, 'build', 'clean')

CONFIG = dict(
    scan='rav41',
    # stage 1-2: capture filter and traversable space
    space=dict(
        voxel=0.01,                                     # ESDF grid; exact distances near surfaces come from a KD-tree
        bounds=((-2.8, 3.0), (-2.3, 2.3), (0.0, 2.3)),  # car, open doors and the station corridors
        outlier_k=16, outlier_std=2.5,                  # statistical floater filter on the capture points
        close_radius=0.02,                              # holes in scanned surfaces up to ~2x this are closed
        car_floor_z=0.15,                               # column tops for the roof lid are taken above this
        body_z=0.95, body_y=1.0,                        # lid footprint: hull of the body above body_z, |y| < body_y
        # visibility: where the phone could have been during the capture
        view_heights=(0.8, 1.1, 1.4, 1.7, 2.0),
        door_view_x=(-0.9, -0.6, -0.3, 0.2, 0.5, 0.8), door_view_y=1.05,
        rays_per_view=20000,
        near_field=0.06,                                # below this ESDF distance, use the exact KD-tree distance
    ),
    zones=dict(forbidden_link=0.010, forbidden_tip=0.002, buffer=0.030),
    min_carrier_margin=0.030,                           # carrier spots keep the whole carrier out of the buffer
    # sim motion, 2x the first speeds (user 2026-10-11: no real car at risk in sim)
    speeds=dict(transit=0.9, approach=0.5, clean=0.2),  # joint inf-norm rad|m per s; clean in m/s on the surface
)

# ---- vacuum tool presets: pick one with CLEAN_TOOL=<name> (or python -m clean.run --tool <name>)
#   od / length: the pipe (length from the YAM flange to the mouth); mouth_d / mouth_h: the nozzle at its end;
#   footprint: width cleaned in one pass; standoff: target hover; tilt_tol: allowed tilt from the surface normal;
#   cell (optional): grid pitch, default 2/3 of the footprint so one footprint disc covers a whole cell.
TOOLS = {
    'vac_pipe': dict(od=0.0254, length=0.150, mouth_d=0.0284, mouth_h=0.010, footprint=0.030, standoff=0.012,
                     tilt_tol=0.26),                    # 1-inch pipe, 15 deg
    'vac_wide': dict(od=0.0254, length=0.100, mouth_d=0.060, mouth_h=0.016, footprint=0.060, standoff=0.012,
                     tilt_tol=0.26),                    # short pipe, 60 mm flared mouth
}
TOOL = os.environ.get('CLEAN_TOOL', 'vac_wide')
if TOOL not in TOOLS:
    raise SystemExit('CLEAN_TOOL=%s: unknown tool (have %s)' % (TOOL, ', '.join(sorted(TOOLS))))
CONFIG['tool'] = dict(TOOLS[TOOL], name=TOOL, wall=0.0015)
CONFIG['cell'] = TOOLS[TOOL].get('cell', round(TOOLS[TOOL]['footprint'] * 2 / 3, 3))
CONFIG['run'] = '%s_%s' % (CONFIG['scan'], TOOL)          # tool-dependent results carry the tool in their names


def register_sim_tool(cfg=CONFIG):
    """Put the chosen tool into the sim's tool tables (cad/sim/export_mjcf.py, reach.py) before a model is built."""
    import math
    import sys
    sys.path.insert(0, os.path.join(REPO, 'cad'))
    sys.path.insert(0, os.path.join(REPO, 'cad', 'sim'))
    import export_mjcf as EX
    import reach as R
    t = cfg['tool']
    EX.TOOL_TIP[t['name']] = t['length'] * 1000
    EX.TOOL_END[t['name']] = (t['mouth_d'] / 2, t['mouth_h'] / 2)
    EX.TOOL_R[t['name']] = t['od'] / 2
    R.TOOL_TOL[t['name']] = t.get('tilt_tol', math.radians(15))
    return t['name']


def path(*parts):
    os.makedirs(BUILD, exist_ok=True)
    return os.path.join(BUILD, *parts)
