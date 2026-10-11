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
