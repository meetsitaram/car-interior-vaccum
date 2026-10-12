# Cleaning algorithm plan: seat cushions first, any robot (2026-10-11)

The plan for the actual cleaning algorithm: capture the interior, split the surfaces into cells the vacuum nozzle
must visit, place the robot and solve its joints, plan a collision-free path through every cell, and show the
cleaning in simulation as a painted area the size of the nozzle. Phase 1 covers the front seat cushions: bottoms
and backs, passenger seat first, then the driver seat.

The planner must not depend on today's robot (a boom-and-slides carrier holding an I2RT YAM). Both parts will be
swapped: the YAM for another 6-DOF arm, the carrier for a stronger 3-4 DOF arm that carries the manipulator.
Background: [RESEARCH.md](RESEARCH.md) (methods), [LESSONS.md](../LESSONS.md) (what went wrong so far).
What was actually built, with diagrams: [ALGORITHM.md](ALGORITHM.md).

## 1. Principles

1. **Task first, robot second.** Stages 1-3 (capture, surfaces, cells) know nothing about any robot. They produce
   a list of cells, each with a point, a normal and a tool-pose tolerance. Only stages 4-6 load a robot.
2. **A robot is a config, not code.** A robot = kinematics (URDF or MJCF) + collision spheres + a split of its
   joints into a **carrier** group (places the manipulator's base) and a **manipulator** group (moves the tool),
   + a tool mount frame + a posture prior. Swapping the YAM or the carrier means a new config file, nothing else.
3. **Hierarchical placement.** The carrier puts the manipulator's base where it covers the most cells from one
   spot, then stays still while the manipulator cleans. The carrier moves only between spots or when a cell
   cannot be reached otherwise.
4. **Safety is a hard constraint, never a cost to trade.** Zones (forbidden, buffer, safe) come from one distance
   field. No link may enter the forbidden zone. Only the nozzle tip may approach the cleaned surface, and only
   along the surface normal.
5. **Every stage writes a file and a picture.** JSON in `build/clean/`, a view in the browser page and/or Isaac.
   A stage is done when its picture looks right to the user and its numbers pass, not when the code runs.

## 2. Pipeline

```mermaid
flowchart LR
  A[1. Capture<br/>points, mesh] --> B[2. Zones<br/>distance field]
  A --> C[3. Surfaces<br/>cushion bottom, back]
  C --> D[4. Cells<br/>grid on the surface]
  D --> E[5. Placement<br/>carrier spots]
  B --> E
  E --> F[6. Manipulator IK<br/>per cell]
  F --> G[7. Path<br/>order, transitions]
  B --> G
  G --> H[8. Simulate and paint<br/>coverage report]
```

### Stage 1: Capture (robot-agnostic)

- **Now:** the rav41 scan, which merges the splat's Gaussian centres with the Scaniverse mesh in the station frame
  (`cad/sim/rav41_cloud.py`, 2.45 M points, mesh and splat agree to 13.5 mm).
- **Later:** depth frames (RGB-D or lidar on the station or the wrist) fused into the same structure. The rest of
  the pipeline sees only the `Scene` interface, so the source can change.
- **Output:** `Scene`: a point cloud, a surface mesh, and a voxel grid at 5 mm.

### Stage 2: Traversable space and zones (robot-agnostic)

The robot may only ever occupy space that the capture has shown to be **free and reachable from outside the car**.
That volume is built once per scan and checked in **every** forward- and inverse-kinematics evaluation, not only
at the end of a plan.

1. **Filter the capture** into a clean obstacle cloud:
   - drop splat floaters (low opacity, oversized Gaussians, isolated clusters);
   - keep thin real parts (seat-belt webbing, headrest posts);
   - merge with the mesh samples.
2. **Voxelise** the cabin plus the door openings and a margin outside the car at 5 mm. Each voxel is one of:
   - **occupied:** has obstacle points;
   - **free:** seen through, meaning a camera ray passed it, or it is in the outside space between the car and
     the station;
   - **unknown:** never observed, for example behind the seats or under the dash.
3. **Traversable space** = free voxels connected to the outside through the door openings, found by a flood
   fill from the station side. **Unknown counts as blocked.** The robot may not enter space the scan never saw,
   so holes in the capture cannot become shortcuts.
4. **Signed distance field (ESDF)** to the nearest blocked voxel, occupied or unknown, at 5 mm resolution. Zones
   by the distance `d`:

| Zone | Distance | Rule |
|---|---|---|
| Forbidden | `d < 10 mm` (links), `d < 2 mm` (nozzle tip) | never entered; a plan that touches it is rejected |
| Buffer | 10-30 mm | allowed, penalised in IK and path costs; transits stay out of it |
| Safe | `d > 30 mm` | free motion |

**How it is used:**

- **FK check:** every robot state the planner creates (IK iterates, path samples, interpolation steps) puts the
  robot's collision spheres through the ESDF: centre distance minus radius, against the zone thresholds. One
  query per sphere, about 100 spheres per robot, so microseconds per state.
- **IK constraint:** the IK step adds a push-away row for every sphere inside the buffer (gradient = ESDF
  gradient), and rejects any solution with a sphere in the forbidden zone. The current point-cloud shell
  (`scanshell.py`) does the same with KD-tree queries; the ESDF replaces it because it is faster and also
  treats unknown space as blocked.
- **Live capture later:** depth frames update the same voxel grid (ray casting marks free and occupied space), so
  the constraint stays the same when the source changes.

Scan error is a few centimetres in places (seen between car_1 and rav41), so the margins live in one config
(`clean/config.yaml`) and the report lists the closest approach per link.

**Output:** `build/clean/space.npz` (occupancy, traversable mask, ESDF), plus browser views of the traversable
volume and the zone shells.

### Stage 3: Surfaces (robot-agnostic)

- Segment each seat into **cushion bottom** and **backrest** by region growing on the normals in seat boxes. The
  heightmap code in `cushion.py` is the starting point for the bottom. The back is near-vertical and tilted, so it
  needs its own normal axis.
- Reconstruct a clean surface patch per region (Poisson or ball-pivoting on the points), with normals pointing
  into the cabin.
- Mark crevices (cushion-back gap, side gaps) as **excluded for phase 1**; they are crevice-nozzle work later.
- **Output:** `build/clean/surfaces/<seat>_<part>.ply`, plus area, mean normal and a curvature map.

### Stage 4: Cells (robot-agnostic)

- Flatten each patch (a planar projection for cushions; LSCM if a patch curves too much) and lay a square grid on
  it. Lift the squares back onto the surface.
- **Cell size comes from the tool.** The nozzle footprint is about 30 mm across at a 5 mm standoff (a 25.4 mm
  pipe), so cells are **25 mm squares**, giving about 20 % overlap between neighbouring footprints.
- Each cell has an id, centre, normal, area, neighbours, its surface (seat and part), and a tool-pose tolerance:
  - the tool axis along the normal, ±15° tilt;
  - **free spin about the axis**, because a round pipe looks the same at any spin. That frees one degree of
    freedom for IK and for avoiding collisions.
- Rough count: a cushion is about 0.5 × 0.5 m and a back about 0.5 × 0.6 m, so about 900 cells per seat and
  1800 for both front seats.
- **Output:** `build/clean/cells.json`, plus a browser view of the grid on the seats.

### Stage 5: Placement (hierarchical IK, level 1: where the carrier goes)

Choose the fewest carrier spots that together cover every reachable cell.

1. **Manipulator reach map**, computed offline once per manipulator, in the style of RM4D (ICRA 2025), so one
   map answers both forward and inverse-reach queries: sample tool poses in the manipulator's base
   frame, run batch IK, and keep a voxel map of reachable poses with a quality score (manipulability, distance to
   joint limits, posture prior). This is the only manipulator-specific table, and it is rebuilt automatically
   when the manipulator changes.
2. **Candidate base poses:** the carrier group samples poses for the manipulator base that it can itself reach
   collision-free, entering through the door gap. That's the carrier's own entry planner; today it's the
   swing/drive/turn/lower/curve-in sequence from `cushion_final.py`.
3. **Score each candidate:** cells whose tool pose, expressed in that base frame, lands in a good voxel of the
   reach map, then a real IK check plus a zone check of the whole robot on those cells.
4. **Weighted set cover**, greedy first, branch-and-bound later (Malhan & Gupta), with spots scored on clearance
   and manipulability, not reach alone: the fewest spots covering the most cells; ties go to more clearance and less carrier
   travel. Score the carrier's door-gap clearance here too, for the request that the boom stay mid-way between
   the front and rear doors.

**Output:** `build/clean/placements.json`: each spot's carrier joints, base pose and cell list. In the browser,
cells are coloured by spot, and grey where no spot reaches them.

### Stage 6: Manipulator IK per cell (level 2), carrier fallback (level 3)

- **Level 2:** at a fixed spot, solve only the manipulator's joints per cell.
  - Damped least squares as in `reach.ik`, but with the spin about the tool axis left free.
  - Zone push-away terms keep links out of the buffer.
  - A **posture prior**: for the YAM, joint 2 within 0-1.75 rad and the elbow bent, as I2RT poses it.
  - Keep several IK solutions per cell (from different seeds), because the path stage chooses between them.
- **Level 3:** only for cells no spot reaches. Unlock the carrier with heavy weights, so it nudges a few
  centimetres while the manipulator does most of the work. If that still fails, the cell is reported as
  unreachable with the reason: out of reach, too close to the car, or joint limits.
- **Output:** `build/clean/ik.json`: per cell, the solution set with clearance and posture quality.

### Stage 7: Path (coverage order and transitions)

- **Before ordering:** check that each patch can be swept continuously from its spot (McGovern & Xiao, T-ASE
  2024); split the patches that can't.
- **Within a spot:** a boustrophedon over the surface grid, rows along the longer side of the patch. The row
  order is fixed by the grid; the choice of IK solution per cell is a dynamic program, IKLink-style, that
  minimises joint travel and avoids reconfiguring mid-row.
- **Between rows or patches at the same spot:** retreat 30 mm along the normal, move in joint space (a straight
  line if zone-clear, otherwise RRT-Connect from `plan_rrt.py`), then approach along the normal.
- **Between spots:** retreat, fold the manipulator to its rest pose, run the carrier move (its entry planner in
  reverse and forward), then unfold.
- **Spot order:** a small TSP over spots per seat. Later, order cells across spots with GTSP over the IK solution
  sets (Wang & Gleicher, ICRA 2025).
- **Checks on the whole time-indexed trajectory:** every link outside the forbidden zone, the tool inside its
  tolerance at every cleaning sample, joint speed limits, and (when both arms work) arm-to-arm distance.
- **Output:** `build/clean/plan.json`, with timed joint trajectories per robot plus cleaning flags.

### Stage 8: Simulate, paint, report

- Play the plan in MuJoCo (later Isaac Sim, now that it runs on the 580.88 driver).
- **Spray-paint effect:** each seat surface gets a fine overlay mesh (about 5 mm vertices). While cleaning, every
  vertex within the nozzle footprint (30 mm across) and within 10 mm of the nozzle mouth is painted. That replaces
  the old thin green lines with a band as wide as the nozzle.
  - Each vertex accumulates a **dose** (time under the nozzle), not just a visited flag. Colour shows the dose:
    light for one pass, saturated for two or more, and a re-pass loop can target low-dose spots.
  - Cells still unpainted at the end are outlined red.
- **Final frame:** both seats fully painted, plus a report:
  - coverage % per surface and seat;
  - unreachable cells, with reasons;
  - closest approach per link, and confirmation that there were zero forbidden-zone entries;
  - number of carrier spots, cleaning time and transit time.
- **Views:** the browser page (three.js vertex colours, playable timeline, splat on or off) and an Isaac render
  of the final state.

## 3. Tool change: 1-inch vacuum pipe

- Replace the brush pad with a straight suction pipe: 25.4 mm outside diameter, 1.5 mm wall, 150 mm long from
  the quick-change flange, open end with a 2 mm chamfer.
- **Collision:** the pipe as a capsule. Only the last 10 mm may enter the 2-30 mm band, and only near-normal to
  the surface (within the ±15° tilt).
- **Cleaning standoff:** 5 mm. The footprint diameter (30 mm), standoff and pipe length go in
  `clean/config.yaml`.
- **Code:** update `export_mjcf.TOOL_TIP` / `TOOL_END` and `reach.Arm.set_tool` so the sim, the URDF and the web
  exports all show the pipe.

## 4. Robot interface (what makes it swappable)

```python
class Robot:                      # built from robots/<name>.yaml + URDF/MJCF
    carrier_joints: list[str]     # place the manipulator base (boom/slides today, a 3-4 DOF arm later)
    manip_joints: list[str]       # move the tool (YAM today)
    tool_frame: str               # pipe mouth, axis = -surface normal when cleaning
    def fk(q) -> dict[str, Pose]
    def jacobian(q, frame) -> ndarray
    def collision_spheres(q) -> (centres, radii)     # per link, for the zone checks
    def limits() -> (lo, hi, vmax)
    def posture_cost(q) -> float                     # e.g. YAM elbow-up prior
    def carrier_entry(q_park, base_pose_goal) -> path | None   # carrier-specific entry planner
```

- `robots/station_yam.yaml` describes today's robot. A swap test (milestone M10) proves the interface:
  - replace the YAM with another 6-DOF arm (for example an AgileX Piper or a UR3e model);
  - replace the carrier with a 4-DOF arm model.
  
  Both must run stages 5-8 without code changes in `clean/`.
- **Collision spheres instead of point-on-geom sampling:** about 10× faster distance queries, and the same
  representation cuRobo uses if we move to GPU batch IK later.

## 5. Code layout

```
clean/
  config.yaml          margins, cell size, tool, standoff, tolerances
  scene.py             Scene: filtered points, voxels, traversable space, ESDF, zones (stages 1-2)
  surfaces.py          seat segmentation, patch reconstruction           (stage 3)
  cells.py             flattening, grid, cell records                    (stage 4)
  tool.py              tool geometry, footprint, contact rule
  robot.py             Robot interface + loader                          (section 4)
  robots/station_yam.yaml
  reachmap.py          offline manipulator reach map
  placement.py         carrier spot candidates, scoring, set cover       (stage 5)
  ik.py                manipulator IK, free spin, posture prior, fallback (stage 6)
  path.py              boustrophedon, solution DP, transitions, checks   (stage 7)
  paint.py             coverage painting and report                      (stage 8)
  run.py               python -m clean.run --scan rav41 --seats front --parts bottom,back
web/clean/             viewer: zones, cells, placements, playback with paint
```

- **Reused from `cad/sim`:** `scanshell` (until the ESDF replaces it), `reach.ik` (the core of `ik.py`),
  `plan_rrt`, `cushion.py` (heightmap seed for stage 3), `anim_export` (playback export), `rav41_cloud`.
- **Retired once `clean/` matches them:** `cushion_*`, `table_station`, `hanging_score`, `coverage_scan`.

## 6. Milestones

Each milestone ends with a picture or animation for review and numbers that pass. Nothing is committed before
review.

| # | Milestone | Deliverable | Passes when |
|---|---|---|---|
| M0 | Plan + interfaces | this doc; `clean/` skeleton with `Scene`, `Robot`, `config.yaml` | user agrees with the plan |
| M1 | Traversable space + zones | filtered cloud, voxel occupancy, flood-filled traversable volume, ESDF; browser views | the volume fills the cabin and door gaps, nothing behind seats or under the dash; 1000 distance queries < 1 ms; every IK/FK state checked |
| M2 | Seat surfaces | passenger + driver, bottom + back patches | patches cover the visible cushion and back; crevices excluded; picture checked |
| M3 | Cells | 25 mm grid on all four patches | ~1800 cells, no holes, normals out of the seat |
| M4 | Vacuum pipe + robot config | 1-inch pipe in sim/URDF/web; `station_yam.yaml` with carrier and manipulator groups | renders show the pipe; FK matches MuJoCo to < 0.1 mm |
| M5 | Reach map + placement | YAM reach map; carrier spots for the passenger seat | cells coloured by spot; ≥ 95 % of bottom cells covered from ≤ 2 spots; boom centred in the door gap |
| M6 | IK per cell | solution sets, posture prior, fallback | each reached cell has ≥ 2 solutions; zero forbidden entries; unreachable cells listed with reasons |
| M7 | Path | boustrophedon + DP + transitions for the passenger bottom | trajectory passes all checks; no reconfiguration mid-row |
| M8 | Paint + report | playback with nozzle-wide paint, final coverage frame | passenger cushion ≥ 98 % painted; report numbers match the animation |
| M9 | Backrest + driver seat | both front seats, bottom + back, both arms | all four patches painted; arm-to-arm clearance checked |
| M10 | Embodiment swap | a second manipulator and a 4-DOF carrier model run M5-M8 unchanged | only YAML/URDF differ; coverage report produced |
| M11 | Isaac playback | the plan played in Isaac Sim with the splat | final render shows painted seats and station |

M1-M3 need no robot, so they can start right away. Today's door-centred pose search (`rav41_station.py`) feeds
M5 as the seed for the carrier spots.

## 7. Later phases (not in phase 1)

- Headliner (interior roof), dash, door cards, console, floor and footwells: skipped for now (user, 2026-10-11).
  Each becomes a new patch type in stage 3; stages 4-8 stay unchanged.
- Rear bench and its back; crevices with a crevice nozzle.

## 8. Decisions to confirm

- **Contact mode:** hover 5 mm above the fabric (pure position control; the default here), or light contact
  with a spring-loaded nozzle? Contact cleans better but needs force control and a compliant tip.
- **Footprint:** 30 mm cleaning width for a 1-inch pipe is an estimate. A wider flared nozzle (for example 60 mm)
  would cut the cell count about 4× and the time about 3×.
- **Seat position:** plan for the scanned position, or ask the customer to move the seats fully back and the
  backs upright first? The second makes plans reusable across cars.
- **Arm split:** the passenger seat by the right arm and the driver seat by the left arm (the default), or let
  placement choose per cell?

## 9. Risks

- **Scan accuracy:** car_1 and rav41 differ by several cm. Plans need a scan of the actual car before cleaning,
  and the 30 mm buffer may need to grow where the scan is sparse, such as the seat backs seen only through doors.
- **Reach through the door gap:** the backrest's upper part and the far side of the cushion may be out of the
  YAM's reach (about 0.6 m) from any spot. M5 measures this early; the answer may push the carrier redesign
  (3-4 DOF arm) forward.
- **Splat floaters** count as obstacles. A filter (opacity, size, cluster) must not delete real thin parts such
  as seat-belt webbing.

## Status (2026-10-11)

Passenger seat, run with `python -m clean.scene | cabin | surfaces | cells | reachmap | placement R | path R | paint R | heatmap R`:

| Milestone | State |
|---|---|
| M0-M4 | done: traversable space, cabin model, seat patches (inside the cabin, backrest bounded by the cushion width), 25 mm cells, 1-inch pipe, robot config |
| M5/M6 placement + IK | 20 mm cells (845 on the passenger seat); 757 reachable from 2 spots + 2 carrier-nudge spots, every carrier spot >= 30 mm from the car |
| M7 path | entry, spots, exit; 437 continuation sweeps + 44 surface walks vs 134 lifts; a repair pass retries skipped cells from cleaned neighbours (100 recovered, 54 left); every frame checked: links >= 10.7 mm, pipe mouth >= 2.1 mm; 707 s of sim motion; arm-to-frame >= 68 mm |
| M8 paint + views | painted: backrest 87.4 %, cushion 88.1 % (hover 4-22 mm counts); page https://claude.ai/artifact/3mcTbvQUHhjLehS1Pk3Tpn (heat painted on the splat, cleaned Gaussians get their real colour back) |

Tool comparison (passenger seat, same station; `clean/config.py` TOOLS, `python -m clean.run --tool <name>`):

| Tool | Cells | Reachable | Skipped | Backrest painted | Cushion painted | Sim time |
|---|---|---|---|---|---|---|
| vac_pipe (25.4 mm, 150 mm, 30 mm footprint) | 845 @ 20 mm | 757 | 54 | 87.4 % | 88.1 % | 707 s |
| vac_wide (60 mm mouth, 100 mm, 60 mm footprint) | 220 @ 40 mm | 189 | 39 | 93.0 % | 64.6 % | 274 s |

The wide nozzle halves the time and suits the flat backrest; on the curved cushion a 60 mm mouth within 15 deg
fits less often and each missed cell leaves a 40 mm gap. Next: more tilt or a 30-35 mm cell for vac_wide, or the
wide nozzle on the backrest and the pipe on the cushion (a tool change per patch).
Pages: pipe https://claude.ai/artifact/3mcTbvQUHhjLehS1Pk3Tpn, wide https://claude.ai/artifact/AsAFR19RBbUQKjpNNV7Tbj.

Station changes this round: telescopic boom (6 nested stages on mimic joints, nothing behind the column), no
cross beams, corner posts with low outboard braces, 1-inch pipe drawn to its rim. Render look: orange boom with
black stripes, YAM black / white like the I2RT arm. Video: [docs/media/seat_cleaning_cinematic.mp4](media/seat_cleaning_cinematic.mp4).

Cabin for phase 1 (`clean/cabin.py`): car centre line from the two cushions (y = +0.057), interior half-widths
0.76 / 0.73 / 0.64 m at z 0.40 / 1.05 / 1.60; x from the rear opening (-1.6) to the windshield base (1.0); z from the
cushions' underside (0.5) to the headliner (1.5). Heat map: only cabin surfaces are coloured; open doors and the
roof outside are a see-through shell; lid and never-seen walls are dropped; the headliner is a hidden layer.

Next:
- Cushion to 95 %: the missing cushion area is mostly its front edge and the door-side bolster; try a second
  carrier spot dedicated to the front edge, Level-3 carrier nudges, and more IK seeds for the skipped cells.
- Driver seat (L) and both arms together (M9); embodiment swap test (M10); Isaac playback (M11).
- Viewer: do not test heavy pages in the app's browser pane (it lags the PC).
