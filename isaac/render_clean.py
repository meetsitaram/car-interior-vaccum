r"""Isaac Sim 5.1: video frames of the cleaning run (clean/render_prep.py inputs).

The car is the NuRec splat (exterior + heat-tinted cabin); the station and YAM are meshes whose body poses are set
per frame from the exported motion; the paint overlay shows the faces cleaned so far (green). Two cameras:
'overview' (the whole run) and 'closeup' (the passenger seat, cleaning part only).

    set OMNI_KIT_ACCEPT_EULA=YES
    C:\Users\PC\isaac\venv\Scripts\python.exe isaac\render_clean.py [--step 4] [--width 1280 --height 720]
"""
import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--usdz", default=os.path.join(REPO, "assets", "scans", "rav41", "rav41_heat_render.usdz"))
ap.add_argument("--data", default=os.path.join(REPO, "build", "clean", "render"))
ap.add_argument("--out", default=os.path.join(REPO, "build", "render_clean"))
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--step", type=float, default=4.0, help="web frames (10 fps) per video frame: 4 = 10x at 24 fps")
ap.add_argument("--subframes", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="render only this many video frames (test)")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.width, "height": args.height,
                     "renderer": "RaytracedLighting", "anti_aliasing": 3})

import json  # noqa: E402

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, Vt  # noqa: E402

for ext in ("omni.usd.schema.omni_nurec_types", "omni.replicator.core"):
    try:
        enable_extension(ext)
    except Exception as e:
        print("[render] extension", ext, "not enabled:", e)
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim("/World/Car", "Xform").GetReferences().AddReference(args.usdz.replace("\\", "/"))
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
dome.CreateIntensityAttr(450.0)
key = UsdLux.DistantLight.Define(stage, "/World/Key")
key.CreateIntensityAttr(1200.0)
UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-50, 0, 30))


def make_mesh(path, v, f, rgb):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), np.int32)))
    m.CreateDoubleSidedAttr(True)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
    pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rgb, np.float32)))
    return m


mz = np.load(os.path.join(args.data, "meshes.npz"))
mo = np.load(os.path.join(args.data, "motion.npz"))
pz = np.load(os.path.join(args.data, "paint.npz"))
bodies = list(mo["bodies"])
ops = {}
for i, name in enumerate(mz["names"]):
    name = str(name)
    m = make_mesh("/World/Robot/%s" % name.replace("-", "_"), mz["v%d" % i], mz["f%d" % i], mz["c%d" % i] / 255.0)
    if name in bodies:
        xf = UsdGeom.Xformable(m)
        ops[bodies.index(name)] = (xf.AddTranslateOp(), xf.AddOrientOp())
paint_v, paint_f, first = pz["v"], pz["f"], pz["first"]
paint = make_mesh("/World/Paint", paint_v, paint_f[:1], np.array([[0.18, 0.82, 0.35]]))
face_first = np.where((first[paint_f] >= 0).all(1), first[paint_f].max(1), np.inf)

import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402

CAMS = {"overview": ((4.6, 0.0, 5.2), (0.1, 0.0, 0.55)), "closeup": ((-0.22, -1.25, 1.62), (0.33, -0.36, 0.74))}
products = {}
for name, (eye, tgt) in CAMS.items():
    cam = rep.create.camera(position=eye, look_at=tgt, focal_length=18.0 if name == "overview" else 16.0,
                            clipping_range=(0.01, 200.0))
    rp = rep.create.render_product(cam, (args.width, args.height))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rp])
    products[name] = an
    os.makedirs(os.path.join(args.out, name), exist_ok=True)
for _ in range(60):
    app.update()

n_web = len(mo["pos"])
interior, exit_ = int(mo["interior"]), int(mo["exit"])
ks = np.arange(0, n_web, args.step)
if args.limit:
    ks = ks[:args.limit]
counts = {"overview": 0, "closeup": 0}
last_painted = -1
for vi, kf in enumerate(ks):
    k = int(kf)
    for bi, (t, o) in ops.items():
        p, q = mo["pos"][k, bi], mo["quat"][k, bi]
        t.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        o.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
    painted = np.nonzero(face_first <= k)[0]
    if len(painted) != last_painted:
        fs = paint_f[painted] if len(painted) else paint_f[:1] * 0
        paint.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(fs)))
        paint.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(fs.ravel(), np.int32)))
        UsdGeom.PrimvarsAPI(paint).GetPrimvar("displayColor").Set(Vt.Vec3fArray([Gf.Vec3f(0.18, 0.82, 0.35)] * max(1, len(fs))))
        last_painted = len(painted)
    rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
    for name, an in products.items():
        if name == "closeup" and not (interior <= k < exit_):
            continue
        img = an.get_data()
        if img is None or getattr(img, "size", 0) == 0:
            continue
        Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(
            os.path.join(args.out, name, "%05d.png" % counts[name]))
        counts[name] += 1
    if vi % 100 == 0:
        print("[render] video frame %d / %d (web frame %d) %s" % (vi, len(ks), k, counts), flush=True)
print("[render] done", counts, flush=True)
app.close()
