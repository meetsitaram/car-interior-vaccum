r"""Isaac Sim 5.1: the scan's NuRec splat alone, rendered from the browser page's viewpoints, to compare quality.

    set OMNI_KIT_ACCEPT_EULA=YES
    C:\Users\PC\isaac\venv\Scripts\python.exe isaac\render_splat.py --usdz assets\scans\rav41\rav41_splat.usdz

Camera eyes / targets are in the repo frame (Z up, nose +X, floor 0), the same as web/rav41 views.
"""
import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--usdz", default=os.path.join(REPO, "assets", "scans", "rav41", "rav41_splat.usdz"))
ap.add_argument("--out", default=None, help="default build/shots/isaac_rav41[_<set>]")
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--warmup", type=int, default=60)
ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--set", default="overview", choices=["overview", "driver"], help="which group of camera views")
args = ap.parse_args()
args.out = args.out or os.path.join(REPO, "build", "shots", "isaac_rav41" + ("" if args.set == "overview" else "_" + args.set))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.width, "height": args.height,
                     "renderer": "RaytracedLighting", "anti_aliasing": 3})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402

for ext in ("omni.usd.schema.omni_nurec_types", "omni.replicator.core"):
    try:
        enable_extension(ext)
    except Exception as e:
        print("[isaac] extension", ext, "not enabled:", e)
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
car = stage.DefinePrim("/World/Car", "Xform")
car.GetReferences().AddReference(args.usdz.replace("\\", "/"))
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")              # splats carry their own (baked) light;
dome.CreateIntensityAttr(300.0)                                    # the dome only matters for meshes
print("[isaac] splat:", args.usdz, flush=True)

import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402

SETS = {}
SETS["overview"] = {
    "drone": ((5.6, -5.4, 4.4), (0.0, 0.0, 0.9)),
    "passenger_door": ((0.2, -1.5, 1.3), (0.4, 0.0, 0.75)),         # the browser blur test view
    "front_cushion": ((0.5, -0.6, 2.4), (0.25, -0.38, 0.7)),
    "dash_from_rear": ((-0.45, 0.05, 1.22), (1.2, 0.0, 0.8)),
    "driver_door": ((1.0, 2.6, 1.5), (0.2, 0.3, 0.75)),
}
SETS["driver"] = {                                                  # driver side (+Y), the sunnier side in rav41
    "driver_seat_from_door": ((0.65, 1.55, 1.30), (0.25, 0.35, 0.70)),
    "driver_cushion_top": ((0.55, 0.95, 1.85), (0.30, 0.40, 0.72)),
    "driver_eye_view": ((-0.05, 0.38, 1.22), (1.60, 0.30, 0.90)),
    "steering_wheel": ((0.15, 0.40, 1.12), (0.85, 0.38, 0.95)),
}
SHOTS = SETS[args.set]
os.makedirs(args.out, exist_ok=True)
cam = rep.create.camera(position=(0, 0, 5), look_at=(0, 0, 0), focal_length=18.0, clipping_range=(0.01, 200.0))
rp = rep.create.render_product(cam, (args.width, args.height))
annot = rep.AnnotatorRegistry.get_annotator("rgb")
annot.attach([rp])
for _ in range(args.warmup):
    app.update()
for name, (eye, tgt) in SHOTS.items():
    with cam:
        rep.modify.pose(position=eye, look_at=tgt)
    for _ in range(args.accum):
        rep.orchestrator.step(rt_subframes=1, pause_timeline=True)
    img = annot.get_data()
    if img is None or getattr(img, "size", 0) == 0:
        print("[isaac] empty frame for", name, flush=True)
        continue
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(os.path.join(args.out, name + ".png"))
    print("[isaac] saved", name, flush=True)
app.close()
