# Car interior cleaning station

A robot station that vacuums a car's interior with the doors open. I2RT YAM 6-DOF arms ride on carrier arms (rail,
column, telescopic boom) along both sides of the car. Everything is planned against a scan of the real car
(Scaniverse Gaussian splat + mesh), and the whole arm must stay clear of the car.

[![Seat cleaning run, rendered in Isaac Sim](docs/media/seat_cleaning.gif)](docs/media/seat_cleaning_cinematic.mp4)

**[Watch the 1080p video](docs/media/seat_cleaning_cinematic.mp4)** (53 s, Isaac Sim): the station drives along its
rail, the telescopic boom reaches in through the door gap, and the YAM vacuums the front passenger seat. The car is
the scanned splat; the cabin is tinted by the planner's map (violet no-touch, orange buffer, yellow reachable seat)
and the cleaned area turns green.

## How it works

```mermaid
flowchart LR
  A["Scan<br/>splat + mesh"] --> B["Traversable space<br/>unknown = blocked"]
  B --> C["Seat surfaces<br/>+ cells"]
  C --> D["Carrier spots<br/>(reach map, set cover)"]
  D --> E["YAM IK per cell<br/>carrier held"]
  E --> F["Path<br/>sweeps, walks, hops"]
  F --> G["Paint + report"]
  B -. checked at every state .-> E
  B -. checked at every frame .-> F
```

1. **Traversable space:** the robot may only occupy space the scan saw as free and reachable from outside. Every
   IK iteration and every frame of motion is checked against it: no link closer than 10 mm to the car, the pipe
   mouth no closer than 2 mm.
2. **Hierarchical IK:** the carrier places the YAM's base where it covers the most cells, then holds still while the
   YAM cleans. The planner is robot-agnostic: the robot is a JSON config (carrier joints, manipulator joints, tool).
3. **Coverage path:** back-and-forth rows over a cell grid sized from the nozzle footprint, with collision-checked
   lifts and RRT moves where a direct sweep is blocked.

Front passenger seat with the 1-inch pipe: **94 % of the backrest and 90 % of the cushion painted**, closest link
10.1 mm. With the 60 mm nozzle the run takes 274 s instead of 707 s. Details and diagrams:
[docs/ALGORITHM.md](docs/ALGORITHM.md).

## Getting started

The repo is standalone: the scan data the pipeline needs is included (no raw scans, no downloads).

```bash
pip install -r requirements.txt
python -m clean.run --tool vac_pipe --side R --from scene
```

That builds everything from the repo's files into `build/clean/` (about 15 minutes on a desktop CPU): the collision
cloud, traversable space, seat surfaces, cells, reach map, carrier spots, IK, the cleaning path, paint and the web
export in `web/clean/`. Use `--tool vac_wide` for the wide nozzle, `--side L` for the driver seat.

| Data in the repo | Used for |
|---|---|
| `assets/scans/rav41/rav41_shareable.spz` | the car as a Gaussian splat: cropped to the car and its slab, licence plate painted out, full quality |
| `assets/scans/rav41/rav41_geometry.ply` | the scan mesh, geometry only (no texture), cropped, in the station frame |
| `assets/scans/rav41/params.json` | the scan-to-station alignment |
| `assets/yam/` | the I2RT YAM model (MIT) |
| `web/rav41/`, `web/clean/` | splat parts and exports for the browser viewers |

Isaac Sim (optional, NVIDIA R580 driver): `python cad/spz_to_nurec.py rav41 --src rav41_shareable.spz --no-crop`
builds the car USDZ; `python -m clean.render_prep` and `isaac/render_cine.py` render the video (see
[CLAUDE.md](CLAUDE.md)).

## Docs

- [docs/ALGORITHM.md](docs/ALGORITHM.md): the cleaning algorithm as built, with diagrams and results
- [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md): the design, milestones, decisions and status
- [docs/RESEARCH.md](docs/RESEARCH.md): surface coverage and constrained coverage literature
- [PLAN.md](PLAN.md): goal, station concept, status
- [LESSONS.md](LESSONS.md): problems met and how they were fixed
- [CLAUDE.md](CLAUDE.md): frames, tools and commands

## Layout

| Folder | Contents |
|---|---|
| `clean/` | the cleaning planner: scene, cabin, surfaces, cells, reach map, placement, IK, path, paint, robot configs |
| `cad/` | parameters, pure-Python station model, Fusion 360 scripts, scan alignment, splat tools |
| `cad/sim/` | MuJoCo model of the station, IK, safety shell, earlier planners |
| `isaac/` | Isaac Sim renders (splat renders, cleaning run, cinematic) |
| `web/` | browser viewers and their data |
| `assets/` | YAM model, scans |
| `docs/` | design docs, research, media |

The rav41 scan in this repo has its licence plate painted out. The raw Scaniverse exports are not included.
