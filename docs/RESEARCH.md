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
