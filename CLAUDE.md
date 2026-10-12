# Car interior cleaning station: working notes for Claude

Read [LESSONS.md](LESSONS.md) first, then [PLAN.md](PLAN.md). Pipeline reference (read-only):
`C:\Users\PC\projects\loco-manip-apparatus` (Fusion via MCP, pure-Python model, MJCF export) and
`C:\Users\PC\projects\x2-groot-vla` (Scaniverse splats: `.spz` + `.glb`, Isaac NuRec).

## Frame and units

- Repo model in **mm**. Origin on the floor under the car's centre, **X** forward (to the nose), **Y** left,
  **Z** up. Fusion is Z-up too (top component `Station`, no rotation); the Fusion API uses cm: convert only in
  `cad/fusion/fxlib.py` (`P()`, `matrix()`). MuJoCo: same axes, metres.
- Parameters: [cad/params.py](cad/params.py). Model: [cad/model.py](cad/model.py) (pure Python primitives).
  Big-arm kinematics: [cad/station_kin.py](cad/station_kin.py). Edit there, not in Fusion.

## Fusion

- MCP server `fusion` (`http://127.0.0.1:27182/mcp`). On `ECONNREFUSED` the user reconnects it with `/mcp`.
- Document: **`Car interior cleaning station`** in project `my-projects`, a **direct design** (no timeline).
  Never touch the CDX-3R or Loco-manip documents.
- Script template (modules reloaded every call):

```python
import sys, importlib, traceback
sys.path.insert(0, r'C:\Users\PC\projects\car-interior-vaccum\cad\fusion')
sys.path.insert(0, r'C:\Users\PC\projects\car-interior-vaccum\cad')
def run(context):
    try:
        import params, station_kin, model, fxlib, station, view
        for m in (params, station_kin, model, fxlib, station, view): importlib.reload(m)
        print(station.rebuild_all())          # or station.main('car' | 'frame' | 'arms')
    except Exception:
        print(traceback.format_exc())
```

- Before the `arms` stage: `python cad/yam.py` (writes the posed YAM meshes `build/yam_<side>.stl`).
- Pictures: `view.shot(name)` -> `build/shots/` (views in `view.VIEWS`); `view.show(hide=(...))` to hide groups.
- Bought parts' components / bodies end in `(buy)` (the YAMs).

## Simulation

- Python: `C:\Users\PC\AppData\Local\Programs\Python\Python312\python.exe` (mujoco 3.x, trimesh, numpy).
- `python cad/sim/export_mjcf.py` -> `cad/sim/station.xml`; `python cad/sim/reach.py` -> reach study
  (`build/reach_<mount>.json`). `CIS_MOUNT=hang|end` switches the YAM mount for studies.
- YAM model: `assets/yam/` (i2rt `yam.xml` v1 + STLs, MIT, commit 120c3c8).

## Scans and realistic renders

- **rav41** (current car, a second, sharper Scaniverse capture of the RAV4): `assets/scans/rav41/`.
  - Alignment is pinned in `cad/rav41_web.py` -> `params.json` (`scan_to_repo` matrix; driveway pitched 4.7 deg,
    levelled). The same script crops to the car + concrete slab, **paints out the front licence plate**, writes
    `rav41_shareable.spz` (full SH, committed) and the web parts `web/rav41/rav41_*.spz`.
  - Raw `rav41.spz` / `rav41.glb` / `rav41.zip` show the plate (and the zip holds GPS): gitignored, never share.
    Nothing downstream needs them; only re-cropping (`cad/rav41_web.py`) does.
  - Collision cloud: `python cad/sim/rav41_cloud.py` (splat centres + mesh samples) -> `build/scan_rav41_pts_v2.npy`,
    from the repo files alone (`rav41_shareable.spz` + `rav41_geometry.ply`; `--raw` uses the raw exports if present);
    `clean.scene` builds it automatically on a fresh clone;
    station pose against it: `python cad/sim/rav41_station.py` -> `web/rav41/station_rav41.glb`.
- **car_1** (first capture; mesh from the user, splat from HF `tinkerbuggy/Car`): `assets/scans/car_1/`,
  `python cad/scan.py car_1` -> `aligned/`. The cushion proof of concept (`cad/sim/cushion_final.py`) runs on it.
- MuJoCo uses the textured mesh (visual) + `cad/sim/scanshell.py` (point-cloud safety shell).
- **Isaac Sim 5.1 on this PC** (venv `C:\Users\PC\isaac\venv`; needs NVIDIA driver **580.88** and Smart App
  Control off): `python cad/spz_to_nurec.py rav41 --src rav41_shareable.spz --no-crop` -> `rav41_splat.usdz`
  (286 MB, gitignored), then `set OMNI_KIT_ACCEPT_EULA=YES` and
  `C:\Users\PC\isaac\venv\Scripts\python.exe isaac\render_splat.py [--set driver]` -> `build/shots/isaac_rav41*/`.
- Browser: `web/rav41/` parts; claude.ai page https://claude.ai/artifact/WQSmQ9MA2KPmUV7KZ3JYGV (rav41 + station,
  station blue, YAM yellow). Older: cushion animation https://claude.ai/artifact/Rd3Ri8DLFp2sDTaQsaHe9R.

## Cleaning algorithm

- Plan: [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md) (stages, robot interface, milestones M0-M11). New code goes in
  `clean/`; keep it robot-agnostic (robots are configs: carrier joints + manipulator joints + tool frame).
- Every FK/IK state is checked against the traversable space (Stage 2 of the plan); unknown space is blocked.
- Tool presets in `clean/config.py` `TOOLS` (`vac_pipe`: 1-inch pipe 150 mm, 30 mm footprint; `vac_wide`: 100 mm pipe,
  60 mm mouth). Pick with `CLEAN_TOOL=<name>`; results carry the tool in their names (`build/clean/*_rav41_<tool>*`).
  Whole pipeline: `python -m clean.run --tool vac_wide --side R` (`--from placement` to skip the scan stages).
- Sim motion runs at 2x the original speeds (user, 2026-10-11): no real car at risk.
- As-built description with diagrams: [docs/ALGORITHM.md](docs/ALGORITHM.md). Arm-vs-frame check:
  `CLEAN_TOOL=vac_pipe python -m clean.frame_check`.
- Videos: `CLEAN_TOOL=vac_pipe python -m clean.paint R`, `python -m clean.render_prep` (NuRec splat, posed meshes in
  the render look, lifted paint), then `isaac/render_cine.py` (cinematic) or `isaac/render_clean.py` (two fixed
  cameras). Preview first: `--width 960 --height 540 --subframes 2` (about 4 min), check frames, then 1080p.
  The README video lives in `docs/media/`.

## Working agreements

- Never `git commit` before the user has reviewed the results. Commit as
  `Sitarama Chekuri <6304083+meetsitaram@users.noreply.github.com>` (set in this repo's git config).
- Every new mistake goes into LESSONS.md as it happens.
- Ambiguous request: state the reading and offer the alternative.
