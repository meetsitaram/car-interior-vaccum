"""Station and car parameters. Repo frame: mm, origin on the floor under the car's centre, X forward (towards the
car's nose), Y left, Z up. Fusion and MuJoCo use the same axes (Fusion in cm, MuJoCo in m: convert at the edge).

The car is a mid-size four-door sedan proxy (Camry / Accord class) with all four doors open. It stands in for a
real scanned or downloaded mesh until one is imported; only the cabin surfaces matter for reach.
"""

# ---------------------------------------------------------------- car (mid-size sedan)
CAR = dict(
    length=4900, width=1840, height=1450,
    wheelbase=2825, track=1600, tyre_r=340, tyre_w=235,
    ground=140,                       # underbody clearance
    sill_z=420,                       # door-opening bottom (top of the rocker)
    belt_z=980,                       # window line
    roof_z=1450,
    floor_z=300,                      # cabin floor (carpet top)
    a_x=900, b_x=-150, c_x=-1100,     # pillar X at the door openings (front opening a..b, rear b..c)
    open_top_z=1300,                  # door-opening top (roof rail underside)
    door_open_deg=65,                 # all four doors opened to the second detent
    door_t=120,                       # door thickness incl. trim
    lhd=True,                         # left-hand drive: driver on +Y
)

# Which car the sim uses: 'proxy' (CAR above, primitives) or 'scan:<name>' (assets/scans/<name>, aligned by
# cad/scan.py: textured visual + point-cloud safety shell). Env CIS_CAR overrides.
CAR_SOURCE = 'scan:car_1'

# ---------------------------------------------------------------- station (portal frame + one big arm per side)
FRAME = dict(
    post_x=2800,                      # posts outside the car's length (+-2450)
    post_y=2350,                      # clear width 4.7 m: the car with its doors open (they reach +-2.0 m)
    beam_z=2500,                      # beam underside: rail plane (crossover roof 1.70 m, doors to ~1.65 m)
    tube=120,                         # 120 x 120 steel box section posts and beams
)

ARM = dict(
    rail_y=2150,                      # Z column line: outside the open doors' swing (+-1.7 m passenger side,
                                      # +-2.0 m at 90 deg), so the column never meets a door
    mast=140,                         # mast section (telescoping 140 / 110 square)
    mast_z_max=2000,                  # mast foot fully up: boom and folded YAM clear the roof edge (1.70 m) and the
                                      # open doors' window frames with the 30 mm shell while the carriage drives
    mast_z_min=650,                   # fully down
    boom=90,                          # boom section (two-stage telescope 90 / 70)
    boom_min=350, boom_max=2200,      # yaw axis to YAM base: the boom slides through the yaw head (like the
    boom_len=2300,                    # column through its carriage) and carries the YAM from outside the doors
    boom_stages=6,                    # telescopic boom: nested stages, each extends an equal share of the travel
    boom_stage_len=450,               # mm per stage; retracted, the stages pack within ~0.05 m behind the yaw axis
                                      # through the opening to the seat
    yaw_range=(-75, 75),              # boom yaw about Z, 0 = straight into the car
    column_len=1550,                  # Z column (mast) from its foot upwards: one stage sliding through the
                                      # carriage's bearing block, like a gantry Z axis; top reaches foot + 1.8 m
                                      # (3.55 m at the highest foot: the bay needs that headroom)
    carriage_z=2370,                  # carriage plate underside (rail on the side beam's underside at beam_z)
    # two sliding axes at the boom end, before the YAM: drop (straight down, lets the YAM work low in the cabin
    # while the boom stays high in the door opening) and shift (across the boom, fore/aft without yawing)
    slides=True,
    drop_max=350,                     # mm
    shift_range=(-200, 200),          # mm
    # wrist tilt at the boom end: 0 = YAM in line with the boom (entering, folded), 90 deg = YAM base facing
    # straight down above the seat, so the YAM alone sweeps the cushion below it
    tilt=(-100, 100),                 # deg: +90 base faces down, -90 base faces up (table-style: the YAM reaches
                                      # over the cushion and brushes downward, its natural workspace)
    bearing_len=300,                  # Z-column bearing block below the carriage plate
    yam_mount='end',                  # 'hang': base under the boom tip, upside down; 'end': base on the boom's end
                                      # face, base axis pointing into the car (env CIS_MOUNT overrides, for studies)
)
ARM['wrist_pitch'] = None             # (lo, hi) deg: optional pitch joint between the boom end and the YAM
import os as _os
CAR_SOURCE = _os.environ.get('CIS_CAR', CAR_SOURCE)
ARM['yam_mount'] = _os.environ.get('CIS_MOUNT', ARM['yam_mount'])
if _os.environ.get('CIS_WRIST'):         # studies: CIS_WRIST=90 -> pitch +-90 deg
    ARM['wrist_pitch'] = (-float(_os.environ['CIS_WRIST']), float(_os.environ['CIS_WRIST']))
if _os.environ.get('CIS_ZMIN'):
    ARM['mast_z_min'] = float(_os.environ['CIS_ZMIN'])
if _os.environ.get('CIS_BOOMMAX'):
    ARM['boom_max'] = float(_os.environ['CIS_BOOMMAX'])

# Showcase pose per side: carriage X, boom height (mast foot Z), boom yaw (deg, + turns towards the nose),
# boom length, YAM joint angles (rad, i2rt yam.xml order), tool on the YAM.
POSE = {
    'L': dict(x=380, z=1150, yaw=20, boom=800, q=[0.0, 1.2, 1.6, -0.5, 0.0, 0.0], tool='vac_crevice'),
    'R': dict(x=-640, z=1100, yaw=-5, boom=850, q=[0.4, 1.1, 1.4, -0.3, 0.0, 0.0], tool='mop_wet'),
}

# Tools: one quick-change plate (Ø63 ISO 9409-1-50-4-M6 flange pattern) per tool.
TOOLS = {
    'vac_crevice': dict(label='vacuum, crevice nozzle', colour='black plastic'),
    'vac_brush': dict(label='vacuum, upholstery brush', colour='grey plastic'),
    'mop_wet': dict(label='wet towel mop pad', colour='mop blue'),
    'wipe_dry': dict(label='dry microfibre wipe pad', colour='wipe yellow'),
    'vac_pipe': dict(label='vacuum, 1-inch suction pipe (25.4 mm, 150 mm long)', colour='black plastic'),
    'vac_wide': dict(label='vacuum, 1-inch pipe 100 mm long with a 60 mm flared mouth', colour='black plastic'),
}
TOOL_ORDER = ['vac_crevice', 'vac_brush', 'mop_wet', 'wipe_dry']
QC_D, QC_T = 63, 22                   # quick-change disc on the YAM flange (tool half + robot half)
