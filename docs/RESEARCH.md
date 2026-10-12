# Research: 3D surface coverage for the cleaning station (2026-10-10)

Literature survey behind the coverage approach. A subagent checked every entry against its arXiv page, project
page or a search snippet; code is marked only where it was confirmed.

## Findings

- **No peer-reviewed work on manipulator coverage of a car interior.** Commercial gantry interior cleaners exist
  ([Confinity Robotics](https://confinityrobotics.com/), patents
  [US 11235471](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11235471),
  [US 12156629](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12156629)) but publish no method.
- **No work learns manipulator coverage from Gaussian splats.**

## Most relevant methods

| Topic | Work | Use for us |
|---|---|---|
| Coverage with redundant arms | [Wang & Gleicher, ICRA 2025](https://arxiv.org/abs/2502.19591): GTSP over IK-solution sets | sequencing strips with 10 DOF + free tool spin |
| Strip execution | [IKLink, ICRA 2024](https://arxiv.org/abs/2402.16154) ([code](https://github.com/uwgraphics/IKLink)) | fewest lift-offs per strip |
| Non-revisiting coverage | [Yang et al., RSS 2020](https://www.roboticsproceedings.org/rss16/p005.pdf) | decompose by IK branch, not Cartesian slices |
| Base / station placement | [Zhang et al. 2023](https://arxiv.org/abs/2304.08246), [B* 2025](https://arxiv.org/abs/2504.12719) | pick few big-arm poses per door by set cover on a reachability map |
| Freeform segmentation | TUM RA-L 2023 (segmentation + coverage for surface finishing) | patch-wise rasters (cushion, back, floor, door card, dash, headliner) |
| Even strips on curved surfaces | heat-method / geodesic tool paths ([JMP 2023](https://www.sciencedirect.com/science/article/abs/pii/S1526612523010599), [IJAMT 2025](https://link.springer.com/article/10.1007/s00170-025-17358-x)) | strips that follow bolsters and door curves |
| Local fill-in on point clouds | [Tactile Ergodic Coverage, T-RO 2025](https://arxiv.org/abs/2402.04862) ([code](https://github.com/idiap/TactileErgodicExploration)) | closed-loop clean-up inside a patch |
| Two-arm split on vehicles | [Nagai et al., IEEE Access 2025](https://arxiv.org/abs/2601.00271) | region assignment per arm, then detailed paths |
| GPU IK / collision | [cuRobo](https://github.com/nvlabs/curobo), [cuRoboV2](https://arxiv.org/abs/2603.05493) | batch IK for reachability maps; 30 mm activation distance on links |
| Fast transitions | [VAMP](https://github.com/KavrakiLab/vamp) | collision-free moves between strips against point clouds |
| Learned path generators | [PaintNet](https://github.com/gabrieletiboni/paintnet), [MaskPlanner](https://arxiv.org/abs/2502.18745), [3D-CovDiffusion](https://arxiv.org/abs/2510.03011) | only after many expert plans exist; no reachability or collision awareness |
| RL for wiping | [Lew et al., ICRA 2023](https://arxiv.org/abs/2210.10865), [arXiv 2502.12599](https://arxiv.org/abs/2502.12599), [Push-Wiper](https://arxiv.org/abs/2608.00730) | high-level "where" decisions or stains; end-to-end RL is brittle |
| Splat collision | [Splat-Nav](https://chengine.github.io/splatnav/), [SplatCtrl](https://arxiv.org/abs/2607.08948), [CollisionSplatting](https://arxiv.org/abs/2609.35619) | research-grade; mesh/ESDF is more mature |

## Recommended approach

1. **Reachability map, then station set cover:** sample the cabin surface; batch IK over the full chain (free spin
   about the tool axis, ~15 deg tilt) records which big-arm poses reach each point shell-clear; choose a few
   stations per door by weighted set cover. This also gives the physical coverage ceiling through the doors.
2. **Segment the surface, strips per patch** (geodesic / heat method at the tool width) instead of global slicing.
3. **Sequence:** GTSP over IK sets (Wang & Gleicher), IKLink-style dynamic programming within strips, region
   split between the arms (Nagai), time-indexed arm-arm collision check.
4. **Collision:** keep the point-cloud shell (or cuRobo on the mesh), 30 mm on links, pad excepted.
5. **Contact:** impedance along the normal plus a compliant pad; scan error makes pure position control unsafe.

RL is not the tool for the coverage problem now; it fits later for local contact behaviour and stains, and
learned path generators only after the classical planner has produced many plans to imitate.

## Constrained 3D coverage: second survey (2026-10-11)

Coverage methods where the whole robot must stay clear of obstacles: arm surface coverage, base placement,
cleaning and disinfection, and inspection tours, which share the structure of set cover plus a collision-free
tour. Every entry was opened and checked; "code" only where the repo was seen.

| Theme | Work | Use for us |
|---|---|---|
| Arm coverage under limits | [McGovern & Xiao, T-ASE 2024](https://doi.org/10.1109/TASE.2023.3313228): continuous, singularity-free coverage of freeform patches | test each seat patch for one continuous sweep before ordering; split patches that fail |
| | [Wilbrandt & Dillmann, arXiv 2026](https://arxiv.org/abs/2602.06749): constraint-manifold exploration for continuous coverage | better per-base coverage score than single-pose reach |
| | [Ly et al., CASE 2023](https://ora.ox.ac.uk/objects/uuid:18de2c34-2bd5-4364-a045-b8a5dabbe2a3): MILP surface order + whole-body control | order surfaces (cushion, back, next seat) with a MILP |
| | [Kabir et al., T-ASE 2017](https://doi.org/10.1109/TASE.2017.2665460): cleaning with multiple setups, branch-and-bound | branch-and-bound over carrier spots; re-pass loop from observed dirt |
| Base placement | [Reuleaux, arXiv 2017](https://arxiv.org/abs/1710.01328) ([code](https://github.com/ros-industrial-attic/reuleaux)) | reference for reach / inverse-reach maps |
| | [RM4D, ICRA 2025](https://arxiv.org/abs/2410.06968) ([code](https://github.com/mrudorfer/rm4d)): one 4D map for forward and inverse reach | the manipulator reach map and base-candidate generator (free tool spin fits a reduced map) |
| | [Malhan & Gupta, ASME IDETC](https://idetc.secure-platform.com/a/solicitations/180/sessiongallery/11496/application/90105): optimal sequence of mobile-manipulator placements | branch-and-bound instead of greedy set cover |
| | [Hassan et al., JIRS 2018](https://opus.lib.uts.edu.au/handle/10453/123911): multi-robot base placement with clearance and manipulability | score spots on clearance and manipulability; split work between two robots |
| | [Zbiss, PhD U. Michigan 2025](https://deepblue.lib.umich.edu/items/022b20f5-0f09-49cb-a707-10d6e73ff59c): collision-free car painting, base placement | split cells between the left and right robots by reachable-volume overlap |
| Cleaning / disinfection | [Thakar et al., RAS 2022](https://doi.org/10.1016/j.robot.2021.103920): spray disinfection coverage with a mobile arm | nozzle-footprint coverage, the closest analogue |
| | [Marques et al., ICRA 2021](https://arxiv.org/abs/2103.14137): UV coverage with collision and occlusion constraints | accumulate a per-cell dose; it drives the paint view |
| | [Mehta et al., arXiv 2022](https://arxiv.org/abs/2203.01286): far-UVC with a mobile arm | baseline system design |
| | [Zhang et al., ICRA 2026](https://arxiv.org/abs/2603.03137): RL coverage on harmonic-UV surfaces (no whole-arm collision) | harmonic UV flattening of seat patches |
| Inspection tours | [Bircher et al., ICRA 2015](https://github.com/ethz-asl/StructuralInspectionPlanner) (code): iterative viewpoint resampling | resample per-cell IK and spin against tour cost |
| | [FC-Planner, ICRA 2024](https://arxiv.org/abs/2309.13882) ([code](https://github.com/HKUST-Aerial-Robotics/FC-Planner), GPL-3.0): skeleton decomposition + LKH | decompose per seat or region, order with LKH |
| | [Cao et al., ICRA 2020](https://publications.ri.cmu.edu/hierarchical-coverage-path-planning-in-complex-3d-environments): hierarchical 3D coverage | confirms our coarse-to-fine structure |
| | [Jing et al., IROS 2019](https://arxiv.org/abs/1908.02901): path-primitive coverage graph | treat each boustrophedon row as a primitive with a cost and a feasibility flag |
| | [IRIS, RSS 2019](https://arxiv.org/abs/1907.00506): near-optimal inspection on a C-space roadmap (manipulator shown) | one roadmap per carrier spot instead of an RRT per gap |
| | [Englot, MIT PhD 2012](https://dspace.mit.edu/handle/1721.1/78209): sampling-based coverage of low-clearance structures | smoothing that keeps coverage |
| Collision model | [Li et al., arXiv 2026](https://arxiv.org/abs/2601.18548): neural configuration-space distance field for mobile manipulators | smooth whole-body clearance for carrier + arm, matching the buffer-zone penalty |

**What changes in [CLEANING_PLAN.md](CLEANING_PLAN.md):**

- **Placement (stage 5):** RM4D-style reach map; score spots on clearance and manipulability; branch-and-bound
  after the greedy first version.
- **Before ordering:** a continuous-coverability check per patch.
- **Ordering (stage 7):** rows as primitives; LKH or a MILP for the order of spots and patches.
- **Paint (stage 8):** a per-cell dose, not a visited flag.
