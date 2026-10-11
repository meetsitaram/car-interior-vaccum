"""Isaac Sim 5.1 (Windows, standalone): car splat (NuRec) + station robot (URDF articulation) + still renders.

    set OMNI_KIT_ACCEPT_EULA=YES
    C:\\Users\\PC\\isaac\\venv\\Scripts\\python.exe isaac\\render_isaac.py --out build\\shots\\isaac

Scene:
  - /World/Car: reference to assets/scans/car_1/car_1_splat.usdz (cad/spz_to_nurec.py; the car alignment is inside
    the USDZ as the NuRec volume's transform, so it lands in the repo frame: Z up, nose +X, floor 0);
  - /World/station: isaac/station/station.urdf imported as one fixed-base articulation (cad/sim/export_urdf.py),
    joints set to isaac/pose_work.json (shell-checked working poses, both arms brushing seats);
  - lighting as in x2-groot-vla's garagelab shots: dome 300 + distant key (az 300, el 40, 3000) + a fill light;
  - an invisible ground plane at z = 0 for physics.
Renders: drone, cabin top, driver door, rear door R, inside -> PNGs.
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--usdz", default=os.path.join(REPO, "assets", "scans", "car_1", "car_1_splat.usdz"))
ap.add_argument("--urdf", default=os.path.join(REPO, "isaac", "station", "station.urdf"))
ap.add_argument("--pose", default=os.path.join(REPO, "isaac", "pose_work.json"))
ap.add_argument("--out", default=os.path.join(REPO, "build", "shots", "isaac"))
ap.add_argument("--width", type=int, default=1600)
ap.add_argument("--height", type=int, default=900)
ap.add_argument("--warmup", type=int, default=120)
ap.add_argument("--accum", type=int, default=24)
ap.add_argument("--gui", action="store_true", help="open the Isaac Sim window instead of rendering headless")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "width": args.width, "height": args.height,
                     "renderer": "RaytracedLighting", "anti_aliasing": 3})

import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

for ext in ("omni.usd.schema.omni_nurec_types", "isaacsim.asset.importer.urdf", "omni.replicator.core"):
    try:
        enable_extension(ext)
    except Exception as e:                                   # the NuRec schema is optional in some builds
        print("[isaac] extension", ext, "not enabled:", e)
app.update()

from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402

world = World(stage_units_in_meters=1.0, physics_dt=1 / 120, rendering_dt=1 / 30)
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# --- car splat
car = stage.DefinePrim("/World/Car", "Xform")
car.GetReferences().AddReference(args.usdz.replace("\\", "/"))
print("[isaac] splat:", args.usdz)

# --- physics floor (invisible)
world.scene.add_default_ground_plane(z_position=0.0)
gp = stage.GetPrimAtPath("/World/defaultGroundPlane")
if gp and gp.IsValid():
    UsdGeom.Imageable(gp).MakeInvisible()

# --- lights (garagelab look)
def light_rot(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    z = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = Gf.Matrix4d(1)
    m.SetRow(0, Gf.Vec4d(*x, 0)); m.SetRow(1, Gf.Vec4d(*y, 0)); m.SetRow(2, Gf.Vec4d(*z, 0))
    return m

dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
dome.CreateIntensityAttr(300.0)
dome.CreateColorAttr(Gf.Vec3f(0.92, 0.92, 0.88))
key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
key.CreateIntensityAttr(3000.0)
key.CreateAngleAttr(1.0)
key.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
UsdGeom.Xformable(key).AddTransformOp().Set(light_rot(300, 40))
fill = UsdLux.SphereLight.Define(stage, "/World/Lights/Fill")
fill.CreateIntensityAttr(360.0)
fill.CreateRadiusAttr(0.3)
UsdGeom.Xformable(fill).AddTranslateOp().Set(Gf.Vec3d(0, 0, 2.2))

# --- station robot from URDF
from isaacsim.asset.importer.urdf import _urdf  # noqa: E402

cfg = _urdf.ImportConfig()
cfg.merge_fixed_joints = False
cfg.fix_base = True
cfg.make_default_prim = False
cfg.import_inertia_tensor = True
cfg.distance_scale = 1.0
cfg.create_physics_scene = False
cfg.self_collision = False
cfg.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
cfg.default_drive_strength = 1e7
cfg.default_position_drive_damping = 1e5
ok, robot_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=args.urdf, import_config=cfg,
                                           get_articulation_root=True)
print("[isaac] station imported:", ok, robot_path)

world.reset()
station = SingleArticulation(prim_path=robot_path, name="station")
station.initialize()
pose = json.load(open(args.pose))["joints"]
names = station.dof_names
q = np.array([pose.get(n, 0.0) for n in names], dtype=np.float32)
missing = [n for n in names if n not in pose]
print("[isaac] dofs:", len(names), "missing in pose:", missing)
station.set_joint_positions(q)
station.set_joint_position_targets(q) if hasattr(station, "set_joint_position_targets") else None
for _ in range(10):
    world.step(render=False)
got = station.get_joint_positions()
print("[isaac] max joint error after settle: %.4f" % float(np.max(np.abs(got - q))))

# --- cameras and renders
import omni.replicator.core as rep  # noqa: E402

SHOTS = {
    "drone": ((-4.6, 4.6, 4.0), (0.0, 0.0, 0.8)),
    "cabin_top": ((-0.35, -0.7, 3.4), (-0.35, 0.0, 0.6)),
    "driver_door": ((0.7, 2.6, 1.55), (0.1, 0.2, 0.75)),
    "rear_door_R": ((-1.0, -2.6, 1.55), (-0.7, -0.1, 0.75)),
    "inside": ((-1.3, 0.0, 1.15), (0.8, 0.0, 0.75)),
}
os.makedirs(args.out, exist_ok=True)
cam = rep.create.camera(position=(0, 0, 5), look_at=(0, 0, 0), focal_length=18.0, clipping_range=(0.02, 200.0))
rp = rep.create.render_product(cam, (args.width, args.height))
annot = rep.AnnotatorRegistry.get_annotator("rgb")
annot.attach([rp])
for _ in range(args.warmup):
    app.update()
from PIL import Image  # noqa: E402

for name, (eye, tgt) in SHOTS.items():
    with cam:
        rep.modify.pose(position=eye, look_at=tgt)
    for _ in range(args.accum):
        rep.orchestrator.step(rt_subframes=1, pause_timeline=True)
    img = annot.get_data()
    if img is None or getattr(img, "size", 0) == 0:
        print("[isaac] empty frame for", name)
        continue
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(os.path.join(args.out, name + ".png"))
    print("[isaac] saved", name)

if args.gui:
    while app.is_running():
        app.update()
app.close()
