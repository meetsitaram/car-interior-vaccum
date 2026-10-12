# Lessons learned

The Fusion + Claude lessons from [loco-manip-apparatus/LESSONS.md](../loco-manip-apparatus/LESSONS.md) apply here
too (stale bounding boxes, grounded occurrences, the top component name must differ from the document name, direct
design so appearances stick, set the camera's `perspectiveAngle` before eye/target). New entries:
issue | cause | do instead.

## Fusion

| Issue | Cause | Do instead |
|---|---|---|
| Half the bodies failed with `3 : invalid name` | `Appearances.itemByName` **raises** on a missing name instead of returning None, and some guessed library names (`Fabric (Gray)`, `Paint - Metal Flake`) don't exist | wrap `itemByName` in try/except; take names from the library listing (`Fabric (Grey)`, `Paint - Metallic (Red)`, `Plastic - Glossy (Grey)`, but `Plastic - Matte (Gray)`) |
| A changed look kept the old colour | the design copy `cis <look>` already existed and is reused | rename the look key, or edit the existing design appearance |
| `app.data.activeProject` raised `InternalValidationError: group` on a new document | no active project for an unsaved doc | find the project by name in `app.data.dataHubs[*].dataProjects` and `doc.saveAs(name, proj.rootFolder, ...)` |

## Simulation

| Issue | Cause | Do instead |
|---|---|---|
| Reach study: most failures were the mast hitting the rail | one long mast box on the slide body pokes through the rail when the foot is high | telescoping mast as two geoms: outer fixed on the carriage, inner on the slide, inner length = carriage underside - highest foot |
| IK reached the targets but through the seats | plain DLS IK ignores collisions | contact-Jacobian rows (push apart within a 30 mm margin) + null-space bias keeping the mast high |
| First reach study ran with the YAMs standing upright, not hung (CAD and sim tips 300 mm apart) | `MjsFrame.alt.xyaxes` is silently ignored when a body is attached to the frame | give frames an explicit `quat` (`export_mjcf.quat_xy`); after any mount change, check the sim base frame against `station_kin.yam_mount` (both must agree to 0 mm / 0) |
| Convex decomposition (CoACD, 228 hulls) of the scan put 47 / 180 cabin-air probes inside hulls | an open, noisy scan shell has no inside; hulls of its pieces fill the air the arm works in | safety shell against scans = arm surface points vs scan surface points in a KD-tree (`scanshell.py`), sampling gap charged to the clearance; MuJoCo keeps only the floor and the textured visual |
| Auto-fit of the scan (`scan.py --fit`) gave yaw 159° and ground -0.99 m instead of 69° / -1.161 m | the whole 17 m scene (garage, driveway) dominates the histograms | fit once on a crop around the car, verify on a top-down picture (`build/shots/scan_yaw.png`), pin the values in `params.json` |
| Uploaded "splat files" were Scaniverse **mesh** exports (GLB + FBX/JPEG chunks), no `.spz` | Scaniverse exports meshes and splats separately | ask for the SPZ (Gaussian splat) export for Isaac NuRec; the GLB mesh is enough for MuJoCo and the safety shell |
| Stopping study runs with `taskkill //IM python.exe` kills every Python process on the PC | image-name kill | start long runs with a PID file or kill by PID / command line |
| Full scan coverage run: 0 / 5539 waypoints, while spot checks reached 4 / 12 | plan waypoints are stored in mm; `run_patch` passed them to the IK (metres) unconverted | convert at the boundary (`run_patch`); smoke-test a planner on one patch against a spot check before a 25-minute run |
| User saw the arms "hanging without connection" | the telescoping mast was drawn as outer + inner stage only; the middle stage existed in Fusion but not in the sim/export, leaving a gap | Z column = one stage sliding through a bearing block on the carriage (gantry Z axis); rail moved under the side beam, carriage cantilevers the column inboard. Same joints, so studies stay valid. Needs ~3.6 m headroom |
| Mesh simplification for the light artifact GLB deleted the big arms' boxes and cylinders | quadric decimation collapses small separate components | never decimate primitive parts; build station files from the full scene |
| Artifact panel covered the whole phone screen | desktop-first panel | fold to a title bar + Controls + one row of views on small or short screens; re-check on resize until the user toggles |
| Isaac Sim 5.1 crashed at launch in rtx.scenedb.plugin (Windows, RTX 5090, driver 610.88) | known: 5.1 is validated on R580 only; newer branches crash on Blackwell | driver 580.88 (user installs it); no setting avoids it; `--no-rtx` starts without rendering |
| Every "YAM alone from a fixed station" score was ~0, while the standalone YAM covered the same layout fully | locking joints by clamping lo = hi left them in the damped-least-squares Jacobian: most of each step went to locked joints and the clip threw it away | zero the Jacobian columns of locked joints (`reach.ik`); test a locked-arm solver against the same layout without the lock |
| YAM hanging base-down could not brush the cushion (1 / 9 points at any depth) | the YAM cannot point its tool along its own base axis (joint limits); its natural workspace is tool anti-parallel (table) or perpendicular to the base axis | for horizontal surfaces: base sideways 15-25 cm above (end mount) or table-style; never base facing the surface |
| Multiprocessing from a heredoc (`python - <<EOF`) respawned crashing workers forever on Windows | spawn workers re-import `__main__`, which a stdin script does not have | put pool code in a script file with `if __name__ == '__main__'` |
| `attach_body` failed for the second YAM (`None`) | `MjsFrame.attach_body` consumes the child spec's body | load `yam.xml` again for every attach |

## Scans (rav41)

| Issue | Cause | Do instead |
|---|---|---|
| Open door tips cut off in the cropped splat | the car box (abs y < 1.65 m) was narrower than the open doors (1.85 m), and off-car Gaussians above the slab were dropped | measure the door reach (histogram of abs y at door height) before boxing the car; box at 1.95 m |
| Front licence plate readable in the splat and in the mesh texture | it is a scan of a real car | `rav41_web.hide_plate` paints the plate box with the surrounding grille colour and zeroes its SH; the raw `rav41.glb` and `rav41.spz` stay out of git |
| car_1 cushion stations all within 13-15 mm of rav41 (shell 30 mm) | a second capture of the same car model still differs by several cm (seat ~15 cm further forward, different door angles); the cushion finder's height window (0.58-0.82 m) and seat box also missed most of rav41's cushion | re-detect the surface per scan (wider box and height window), re-solve with the whole arm seeded at the old stations; never reuse poses across scans unchecked |
| After the 580.88 clean install and reboot the GPU still ran 610.88 | both driver packages stayed in the Windows driver store and Windows binds the newest | Device Manager > Update driver > Let me pick > the 32.0.15.8088 entry; device installation settings = No so Windows Update does not swap it back |
| After that reboot every MuJoCo import failed: "An Application Control policy has blocked this file" | Smart App Control switched from evaluation to enforce and blocks unsigned .pyd/.dll files | the user turned Smart App Control off (Windows Security > App & browser control); check `HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy` VerifiedAndReputablePolicyState (0 off, 1 on, 2 evaluation) |
| Isaac Sim crashed at launch on 610.88 | R580 only | on 580.88 it starts in 20 s; `isaac/render_splat.py` renders the NuRec splat headless |

## Cleaning planner (clean/)

| Issue | Cause | Do instead |
|---|---|---|
| Point-normal segmentation of the seats gave fragments (0.01-0.12 m^2) | splat points on fabric are noisy and sparse, so PCA normals scatter | ray-cast the traversable space (closed, unknown = blocked) per seat part; normals from the distance-field gradient; keep the depth-consistent largest region (drops the console armrest 13 cm above the cushion) |
| A flood fill from outside would let the arm pass the windshield | glass is invisible to the scan | roof lid: inside the hull of the upper body, block above each column's top when that top is above the beltline; never lid the door-gap columns |
| Seat interiors and under-seat space counted as free | the scan never saw them; the flood fill leaks through open undersides | visibility rays from where the phone could have been; inside the car footprint only seen space is free |
| IK from the reach map's own seed drifted 32 cm away | orientation rows were d(axis)/dq but the error was a rotation vector | error = wanted axis - current axis when the rows are d(axis)/dq |
| IK stopped 2-3 cm short of every cell | clustered spheres on the pipe (up to 20 mm, past the mouth) touched the seat first | exact spheres along the pipe axis, the lowest touching the mouth plane |
| Seat patches spilled onto the open door; the heat map coloured the hood, engine bay and car underside as interior | no explicit cabin: "inside" was the roof-lid footprint | cabin model (clean/cabin.py): centre line from the two cushions, interior half-widths, phase-1 x/z box; patches and heat map use it |
| Vertical streaks and blobby walls in the heat map | marching cubes draws the sides of the roof lid and the boundaries of never-seen space as surfaces | drop faces whose blocked side is lid or unknown with no scanned point at the face |
| A heavy WebGL page in the app's browser pane lagged the whole PC (and leftover tail -f watches added up) | the pane renders on the integrated GPU; 18 Monitor shells stayed alive | publish and view on the phone / Chrome; kill own watch shells after runs; prefer one background command with a single notice |
| 159 cells skipped although each cell's own lift / set-down was fine | the hop between lifted poses started from the previous cell in row order, often another row and IK branch, and the RRT gave up | repair pass: retry each skipped cell from a cleaned neighbour (hop there, walk across) - recovered 100 |
| The idle arm showed as collapsed on the floor | the exporter left the unused side at zero joints | park the other side explicitly in every exported frame |
| Paint and nozzle hidden by a 25 mm cell grid: corners of hopped cells unpainted | one 30 mm disc does not cover a 25 mm square's corners | 20 mm cells: one footprint disc covers a whole cell |

| A fresh clone painted 3.6 % of the cushion (the main repo 88 %) | lifting the pipe off the last backrest cell had no IK solution from that posture, so every cushion cell's move failed at the same place; the main run had only been lucky | when the straight lift fails, plan out from the (checked) current pose; fall back through the folded posture; keep the last cell across patches. Fresh clone: 93.8 % / 89.5 %, 13 cells skipped |
| On a fresh clone the cabin and the seat surfaces each waited on the other (endless loop) | the cabin's centre line came from the surfaces, which clip to the cabin | the cabin finds the cushions by ray casting directly |
| A fresh clone could not build the collision cloud | it read the raw splat and the textured mesh, which are not in the repo | build from rav41_shareable.spz + rav41_geometry.ply (plate-free geometry); same cloud within 2 mm; clean.scene builds it automatically |

## Renders (Isaac Sim)

| Issue | Cause | Do instead |
|---|---|---|
| Cinematic frames slowed from 0.1 s to 3+ s each as the render went on | `rep.modify.pose` per frame adds Replicator graph nodes | a plain USD camera prim, its transform set each frame |
| Camera "fluttered" while tracking the arm along the rail | it followed the YAM base, which rocks with every yaw / slide move | follow only the carriage's x; compute the whole camera path first and smooth it over time |
| The boom reach-in was missed | the entry is about 1.5 s of sim time and happened during a camera move | slow motion (0.4x, marked) on a held wide shot for the column drop and boom reach |
| Green paint showed in patches on the seats | the overlay sat inside the splat's fuzzy fabric layer | lift the overlay 12 mm along its normals; a face shows once 2 of its 3 corners are cleaned |
| Paint appeared on the wrong areas | paint vertices merged in GLB node order, first-clean data in sorted patch order | merge patches in sorted order in render_prep |
| A preview came out all black | the renderer failed to start that run (no error) | check frames for darkness after every render before encoding |
| Long renders found bad after 45 min | no preview | 540p / 2-subframe full-length preview first, contact sheets of frames during the render |
