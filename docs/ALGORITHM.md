# Cleaning algorithm, as built (2026-10-11)

How the planner in [`clean/`](../clean) turns a scan of the car into a collision-checked cleaning run. The design
behind it, with milestones and open decisions, is in [CLEANING_PLAN.md](CLEANING_PLAN.md); the literature is in
[RESEARCH.md](RESEARCH.md); the problems met along the way are in [LESSONS.md](../LESSONS.md).

Phase 1 cleans the front seats (cushion and backrest). The planner knows nothing about the robot until stage 5, so
the arms can be swapped later.

## 1. Pipeline

```mermaid
flowchart LR
  subgraph car["Robot-agnostic: the car"]
    S1["1 Capture<br/>splat centres + mesh<br/>2.45 M points"] --> S2["2 Traversable space<br/>voxels, ESDF, zones"]
    S2 --> CB["Cabin model<br/>centre line, walls,<br/>phase-1 box"]
    S2 --> S3["3 Seat surfaces<br/>ray-cast patches"]
    CB --> S3
    S3 --> S4["4 Cells<br/>grid from the tool<br/>footprint"]
  end
  subgraph robot["Robot-specific: one JSON + model"]
    RM["Reach map<br/>4 M YAM samples"] --> S5
    S4 --> S5["5 Placement<br/>carrier spots,<br/>set cover"]
    S5 --> S6["6 IK per cell<br/>YAM only,<br/>carrier held"]
    S6 --> S7["7 Path<br/>sweeps, walks,<br/>hops, repair"]
  end
  S7 --> S8["8 Paint + report<br/>coverage, clearance"]
  S8 --> V["Views<br/>web page, Isaac video"]
  S2 -. every FK / IK state .-> S5
  S2 -. every FK / IK state .-> S6
  S2 -. every frame .-> S7
```

Run it end to end: `python -m clean.run --tool vac_pipe --side R` (each stage is also its own module).

| Stage | Module | Output |
|---|---|---|
| 1-2 | `scene.py` | `build/clean/space_rav41.npz`: voxel labels, distance field, near-field point set |
| cabin | `cabin.py` | `cabin_rav41.json`: centre line from the two cushions, wall half-widths, phase-1 box |
| 3 | `surfaces.py` | `surfaces_rav41.npz`: four patches (both seats, cushion + backrest) as depth maps |
| 4 | `cells.py` | `cells_rav41_<tool>.json`: cells with centre, normal, neighbours, tool tolerance |
| - | `reachmap.py` | `reachmap_station_yam_<tool>.npz`: YAM reach in its base frame |
| 5-6 | `placement.py`, `ik.py` | `placements_rav41_<tool>_<side>.json`: carrier spots and IK solutions per cell |
| 7 | `path.py` | `plan_rav41_<tool>_<side>.json`: timed joint trajectory, cleaning flags |
| 8 | `paint.py`, `heatsplat.py` | `web/clean/`: coverage paint, heat-tinted splat, robot animation, report |

## 2. The constraint: traversable space

The robot may only be where the scan has shown free space that is reachable from outside the car. Every robot
state the planner creates (IK iterations, path samples, interpolated frames) is checked against it.

```mermaid
flowchart TB
  P["Capture points<br/>(floaters filtered)"] --> O["Occupied voxels<br/>(10 mm, holes closed)"]
  O --> L["Roof lid<br/>seals glass above the<br/>body's beltline"]
  O --> VIS["Visibility rays from<br/>where the phone was"]
  L --> B["Blocked = occupied<br/>+ lid + never seen"]
  VIS --> B
  B --> FF["Flood fill from outside<br/>through the door gaps"]
  FF --> T["Traversable space"]
  T --> E["Distance field (ESDF)<br/>+ exact KD-tree near surfaces"]
  E --> Z{"Zones by distance d"}
  Z -->|"d < 10 mm (links)<br/>d < 2 mm (pipe mouth)"| F["Forbidden: rejected"]
  Z -->|"10-30 mm"| BU["Buffer: allowed,<br/>pushed away in IK"]
  Z -->|"> 30 mm"| SA["Safe"]
```

- **Unknown counts as blocked.** Inside the seats, behind trim and under the dash the scan saw nothing, so the
  robot may not go there; holes in the capture cannot become shortcuts.
- **The robot as spheres.** About 1,700 spheres per side cover every collision geom: coarse on the carrier, fine
  on the YAM, exact along the vacuum pipe, and a ring on a wide nozzle's rim. One FK + clearance query takes
  about 0.2 ms.
- **The cabin model** (centre line from the two cushions, interior half-widths, x from the rear opening to the
  windshield base, z from the cushions' underside to the headliner) separates interior from exterior: open doors,
  door cards, hood and engine bay are exterior.

## 3. Hierarchical IK: carrier places, manipulator cleans

```mermaid
sequenceDiagram
  participant C as Cells (one seat)
  participant P as Placement
  participant R as Reach map (YAM)
  participant K as IK (YAM only)
  participant N as Carrier nudge
  P->>P: sample 30,000 carrier poses, keep those clear with the YAM folded and >= 30 mm carrier margin
  loop greedy set cover
    P->>R: which cells can the YAM reach from this base pose? (position + tool axis, free spin)
    R-->>P: claimed cells + IK seeds
    P->>K: verify each claimed cell (carrier held, warm start from the neighbour)
    K-->>P: verified cells + solution sets
  end
  P->>N: cells still unreached
  N-->>P: small carrier moves (<= 0.12) as extra spots, re-verified with the carrier held
```

- **Level 1, the carrier** (rail, column, yaw, telescopic boom, drop, shift, tilt) puts the YAM's base where it
  covers the most cells, then holds still while the YAM cleans. Spots are scored by reach-map claims with a bonus
  for carrier clearance, which keeps the boom centred in the door gap.
- **Level 2, the manipulator.** Damped least squares on the YAM's 6 joints:
  - position rows weighted along the surface, soft along the normal: the mouth may hover anywhere from 4 to
    22 mm above the fabric (anything in that band cleans);
  - two orientation rows: the pipe axis within 15 deg of the surface normal, spin free;
  - push-away rows for spheres in the buffer: hard near the forbidden zone, soft in the rest of the buffer;
  - the YAM's posture held to the I2RT style (joint 2 between 0 and 1.75 rad, elbow bent).
- **Level 3, nudges.** Cells no spot reaches get a solve over all joints from the nearest spot; small carrier moves
  become extra spots.

## 4. Path: sweep, walk, hop, repair

```mermaid
stateDiagram-v2
  [*] --> Entry: park -> rail -> door gap -> lower -> curve in
  Entry --> Row
  state Row {
    [*] --> Next
    Next --> Sweep: neighbour, continuation IK from the current posture, segment clear
    Next --> Walk: neighbour, Cartesian sub-steps along the surface all clear
    Next --> Hop: otherwise: lift 3 cm (or 7 cm), RRT-Connect in joint space, set down
    Next --> Skip: no checked hop
    Sweep --> Next
    Walk --> Next
    Hop --> Next
  }
  Row --> Repair: skipped cells
  Repair --> Row: from a cleaned neighbour, hop there, walk across
  Row --> NextSpot: fold, carrier move, unfold
  NextSpot --> Row
  Row --> Exit: fold, retrace the entry in reverse
  Exit --> [*]
```

- **Order:** boustrophedon over each patch's grid; a Viterbi pass picks one IK solution per cell so joint motion
  between neighbours is smallest.
- **Every segment is checked** at 5 mm / 0.005 rad steps; a move that cannot be checked is never added. The final
  trajectory is re-verified frame by frame.
- **Entry** is the robot config's ordered joint-group moves (`entry_sequence`), with a searched lowering yaw so the
  folded YAM comes down in the gap between the open doors; the exit retraces it.

## 5. Results, passenger seat (rav41 scan)

| Tool | Cells | Backrest painted | Cushion painted | Sim time | Closest link / pipe mouth |
|---|---|---|---|---|---|
| `vac_pipe`: 25.4 mm pipe, 150 mm, 30 mm footprint | 849 @ 20 mm | 93.8 % | 89.5 % | 695 s | 10.1 / 2.1 mm |
| `vac_wide`: 60 mm mouth, 100 mm pipe | 220 @ 40 mm | 93.0 % | 64.6 % | 274 s | 10.3 / 2.0 mm |

Reproduced from a fresh clone (repo files only, no raw scans): 13 of 849 cells skipped. The arm-to-frame check
(`clean/frame_check.py`) finds nothing within 68 mm over the whole run. The video and the web page show an earlier
run of the same pipeline (87.4 % / 88.1 %), before the lift-off fix in the path planner.

## 6. The station

```mermaid
flowchart LR
  F["Portal frame<br/>side beams on corner posts,<br/>low outboard braces,<br/>no cross beams"] --> X["Carriage<br/>x along the rail"]
  X --> Z["Column<br/>z through the carriage"]
  Z --> Y["Yaw head"]
  Y --> B["Telescopic boom<br/>6 nested stages<br/>(one joint + mimics)"]
  B --> D["Drop slide"] --> SH["Shift slide"] --> TI["Wrist tilt"]
  TI --> YAM["I2RT YAM<br/>6 DOF"] --> T["Vacuum tool<br/>preset in clean/config.py"]
```

Carrier joints and manipulator joints are named in [`clean/robots/station_yam.json`](../clean/robots/station_yam.json)
with the posture limits, rest pose, park pose, entry sequence and boom mimic joints. A different carrier or arm is a
new JSON plus its model.

## 7. Views

- **Web page** (three.js + Spark): the splat with the station animated. The default "surface map" tints the
  cabin's Gaussians (violet no-touch, orange buffer, yellow reachable seat); cleaned Gaussians get their real
  colour back as the nozzle passes; the exterior keeps its scan colours. Built by `clean/heatsplat.py` and
  `clean/paint.py`.
- **Isaac Sim video**: `python -m clean.render_prep`, then `isaac/render_cine.py`. The splat is a NuRec volume, the
  station and YAM are meshes posed per frame, and the paint is a mesh lifted above the fabric. Camera paths are
  computed for the whole video, then smoothed over time.
