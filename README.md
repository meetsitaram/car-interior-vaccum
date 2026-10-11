# Car interior cleaning station

A robot station that vacuums and wipes a car's interior with the doors open. Two I2RT YAM 6-DOF arms ride on
bigger carrier arms on rails along both sides of the car. Everything is planned against a scan of the real car
(Scaniverse Gaussian splat + mesh), and the whole arm must stay clear of the car.

- [PLAN.md](PLAN.md): goal, station concept, status
- [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md): the cleaning algorithm, stage by stage (current work)
- [docs/RESEARCH.md](docs/RESEARCH.md): surface coverage literature
- [LESSONS.md](LESSONS.md): problems met and how they were fixed
- [CLAUDE.md](CLAUDE.md): frames, tools and commands

Layout: `cad/` (parameters, pure-Python model, Fusion 360 scripts, scan alignment, splat tools), `cad/sim/`
(MuJoCo model, IK, safety shell, planners), `isaac/` (Isaac Sim renders), `web/` (browser viewers and their
data), `assets/` (YAM model, scans).

The rav41 scan in this repo has its licence plate painted out. The raw Scaniverse exports are not included.
