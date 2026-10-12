# Plan

## Goal

A station that cleans a car's interior with all four doors open. Two i2rt YAM arms (6-DOF, about 0.6 m reach)
are each carried by a bigger arm that runs on an overhead rail along one side of the car. Together they must
reach every cleanable cabin surface. The tools:

| Tool | Use |
|---|---|
| vacuum, crevice nozzle | floors, footwells, seat gaps |
| vacuum, upholstery brush | seat cushions and backs |
| wet towel mop pad | hard trim, console, glass inside |
| dry microfibre wipe pad | dash, screens, headliner, drying after the mop |

Reading of "two vacuum, wet towel mop and dry wipe": a set of four quick-change tools shared by both arms
through a dock on each side. The alternative is that each arm keeps a vacuum permanently and swaps only mop/wipe
heads; that is a one-line change in `params.TOOLS` / `POSE`.

## Concept (v0, in Fusion: `Car interior cleaning station`)

- **Portal frame**: four 120 mm box posts at X = ±2.8 m, Y = ±1.35 m, beams at Z = 2.3 m. The car drives through:
  2.7 m clear width (mirrors ±1.04 m), 5.6 m long.
- **Rails**: one per side, carried inboard on outriggers to Y = ±1.15 m, just outside the body side (±0.92 m).
  Two linear guides + rack, cable carrier on top.
- **Big arm per side** (4 axes): X carriage on the rail -> telescoping vertical mast (foot Z 0.65-1.5 m) ->
  boom yaw at the mast foot (±75°) -> two-stage telescoping horizontal boom (0.35-1.25 m) -> YAM.
  The mast stands between the open door and the next pillar. Going between the front and rear openings it lifts
  above the door tops (Z > 1.3 m) to pass the open rear door.
- **YAM mount**: hung under the boom tip (`hang`) or on the boom's end face pointing into the car (`end`); the
  reach study decides.
- **Tool dock** per side at the front posts: four forks, shop vac, towel-wetting tank.
- **Car**: parametric mid-size sedan proxy ([cad/params.py](cad/params.py) `CAR`), doors at 65°. It will be
  replaced by the user's Scaniverse scan (below).

## Reach study ([cad/sim/reach.py](cad/sim/reach.py))

568 target points on 14 cabin surfaces, each with the tool it needs. Collision-aware IK on the nearer arm, then
the other. A point counts as reached when the tip is within 15 mm, the tool axis is within 35° of the surface
normal, and the arm is within 5 mm of touching the car.

v0 results on the sedan proxy (2026-10-10, 6 IK seeds per arm per point):

| Surface | `hang` | `end` (chosen) |
|---|---|---|
| front floor L / R | 5 / 5 of 20 | 9 / 10 of 20 |
| rear floor L / R | 10 / 10 of 15 | 10 / 10 of 15 |
| front seat cushions L / R | 20 / 22 of 25 | 20 / 20 of 25 |
| rear bench cushion | 54 / 65 | 52 / 65 |
| front seat L back | 23 / 30 | 25 / 30 |
| rear bench back | 47 / 60 | 48 / 60 |
| dashboard top | 0 / 39 | **39 / 39** |
| dashboard face | 19 / 26 | 18 / 26 |
| centre console top | 11 / 12 | 10 / 12 |
| headliner | 104 / 156 | 106 / 156 |
| windshield inside | 8 / 60 | 24 / 60 |
| **total** | **338 / 568 (60 %)** | **401 / 568 (71 %)** |

With `hang`, the YAM hangs below the boom, and the boom has to pass under the door-opening top (1.30 m). That
leaves no room above the dash. `end` keeps the YAM at boom height. Remaining gaps: the front footwells (under
the dash, pedal box), the lower windshield, and the headliner edges. Some failures may be IK local minima (only
6 seeds), so check with more seeds before changing hardware.

## Status (2026-10-11)

- **Scans:** car_1 (first) and rav41 (sharper, current), both aligned to the station frame. rav41 is cropped to
  the car and its slab with the licence plate painted out; see CLAUDE.md.
- **Station:** Z column outside the open doors, long boom through a yaw head, drop and shift slides and a wrist
  tilt carry the YAM, which enters folded in its rest pose. Safety shell: 30 mm on every link.
- **Cushion proof of concept (car_1):** front passenger cushion 95 % covered (50 / 55 waypoints), minimum
  clearance 30.0 mm, with the outer arm locked and the YAM alone sweeping.
- **rav41 pose:** the car_1 stations come within 14 mm of rav41 (the seat sits about 15 cm further forward), so
  poses are re-solved per scan. The YAM is now kept in the I2RT posture (joint 2 at most 1.75 rad, elbow bent),
  and the boom pose is chosen for the most clearance between the front and rear doors.
- **Rendering:** browser (Spark) and Isaac Sim 5.1 NuRec both work. Interior detail is limited by the capture:
  views over the dash are clean; close views of the seats and door openings stay soft.

- **Cleaning planner (clean/):** robot-agnostic pipeline from scan to collision-checked cleaning run; passenger
  seat 87 % backrest / 88 % cushion painted with the 1-inch pipe; see [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Next

The cleaning algorithm, step by step: [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md). Phase 1 covers the front
seat cushions, bottoms and backs, and keeps the planner independent of the robot (the YAM and the carrier will
both be swapped later).
