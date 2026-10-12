r"""Isaac Sim 5.1: a cinematic of the cleaning run (clean/render_prep.py inputs).

Shots (video seconds at 24 fps):
  1. orbit, robot parked: left side of the car -> around the front -> right side, close to the YAM arm
  2. entry at 1x: the camera tracks the carriage along the top rail, then moves in slightly above and in front of
     the seats while the boom lowers between the doors and stretches in to the seat
  3. cleaning at 1x for a few seconds
  4. the rest of the cleaning compressed into CLEAN_FAST seconds, the speed marked at the bottom ("46x")
  5. fold and retract at 1x, the camera pulling back out to the rail
Motion between the 10 fps animation frames is interpolated (positions lerped, rotations normalised-lerped).

    set OMNI_KIT_ACCEPT_EULA=YES
    C:\Users\PC\isaac\venv\Scripts\python.exe isaac\render_cine.py
"""
import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--usdz", default=os.path.join(REPO, "assets", "scans", "rav41", "rav41_heat_render.usdz"))
ap.add_argument("--data", default=os.path.join(REPO, "build", "clean", "render"))
ap.add_argument("--out", default=os.path.join(REPO, "build", "render_cine"))
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--subframes", type=int, default=4)
ap.add_argument("--orbit", type=float, default=6.0, help="seconds")
ap.add_argument("--clean_slow", type=float, default=12.0, help="seconds of cleaning at 1x")
ap.add_argument("--clean_fast", type=float, default=15.0, help="seconds for the rest of the cleaning")
ap.add_argument("--limit", type=int, default=0)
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
        print("[cine] extension", ext, "not enabled:", e)
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim("/World/Car", "Xform").GetReferences().AddReference(args.usdz.replace("\\", "/"))
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(450.0)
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
POS, QUAT = mo["pos"], mo["quat"]
web_fps = float(mo["fps"])
ops = {}
for i, name in enumerate(mz["names"]):
    name = str(name)
    m = make_mesh("/World/Robot/%s" % name.replace("-", "_"), mz["v%d" % i], mz["f%d" % i], mz["c%d" % i] / 255.0)
    if name in bodies:
        xf = UsdGeom.Xformable(m)
        ops[bodies.index(name)] = (xf.AddTranslateOp(), xf.AddOrientOp())
paint_v, paint_f, first = pz["v"], pz["f"], pz["first"]
GREEN = Gf.Vec3f(0.18, 0.82, 0.35)
paint = make_mesh("/World/Paint", paint_v, paint_f[:1], np.array([[0.18, 0.82, 0.35]]))
ff = np.where(first[paint_f] >= 0, first[paint_f], np.inf)
face_first = np.sort(ff, axis=1)[:, 1]                   # a face shows once 2 of its 3 corners are cleaned

# ---- timeline: (video time -> web frame, speed label) and camera keyframes
marks = json.loads(str(mo["marks"]))
interior, exit_ = int(mo["interior"]), int(mo["exit"])
fold_k = next((int(f) for f, l in marks if l.startswith("fold the manipulator")), exit_)
k_lower = next((int(f) for f, l in marks if l.startswith("lower the column")), max(0, interior - 15))
n_web = len(POS)
carr_i = bodies.index("carriage_R")                     # follow only its travel along the rail (x): no wobble
fps = args.fps
SLOW = 0.4                                               # slow motion for the column lowering + boom reach-in
segs = []                                                # (n video frames, k0, k1, speed label)
segs.append((int(args.orbit * fps), 0.0, 0.0, ""))
segs.append((int(k_lower / web_fps * fps), 0.0, float(k_lower), "1x"))
segs.append((int((interior - k_lower) / web_fps / SLOW * fps), float(k_lower), float(interior), "%gx" % SLOW))
k_slow = interior + args.clean_slow * web_fps
segs.append((int(args.clean_slow * fps), float(interior), k_slow, "1x"))
speed = (fold_k - k_slow) / web_fps / args.clean_fast
segs.append((int(args.clean_fast * fps), k_slow, float(fold_k), "%dx" % round(speed)))
segs.append((int((n_web - 1 - fold_k) / web_fps * fps), float(fold_k), float(n_web - 1), "1x"))
timeline = []                                            # per video frame: (k, label, segment index, t in segment)
for si, (n, k0, k1, lab) in enumerate(segs):
    for j in range(n):
        t = j / max(1, n - 1)
        timeline.append((k0 + (k1 - k0) * t, lab, si, t))
print("[cine] segments:", [(n, round(k0), round(k1), lab) for n, k0, k1, lab in segs], "speed x%.1f" % speed, flush=True)


def smooth(t):
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t


def bezier(a, c, b, u):
    return (1 - u) ** 2 * np.asarray(a, float) + 2 * (1 - u) * u * np.asarray(c, float) + u ** 2 * np.asarray(b, float)


def carriage_x(k):
    k0 = int(np.floor(k)); k1 = min(k0 + 1, n_web - 1); a = k - k0
    return float(POS[k0, carr_i][0] * (1 - a) + POS[k1, carr_i][0] * a)


def track_cam(k):
    """Ahead of the carriage (toward the nose) and a little outboard, looking back along the rail at the arm as it
    comes on; follows the carriage along x only (fixed offset), so the shot leads the motion."""
    cx = carriage_x(k)
    return np.array([cx + 1.5, -1.25, 2.45]), np.array([cx - 0.2, -2.2, 1.8])   # inboard, ahead: the boom and YAM side-on, clear of the column


def orbit_cam(t):
    """Left side -> front -> right side, ending at the tracking position beside the parked arm."""
    centre = np.array([0.0, 0.0, 0.9])
    if t < 0.75:                                         # circle from +y (left) through +x (front) to -y (right)
        a = np.pi / 2 - smooth(t / 0.75) * np.pi
        eye = centre + np.array([5.4 * np.cos(a), 5.4 * np.sin(a), 1.2 + 0.6 * np.sin(np.pi * t / 0.75)])
        return eye, centre
    u = smooth((t - 0.75) / 0.25)                        # dolly in to the parked arm
    e1, c1 = track_cam(0.0)
    return lerp(centre + np.array([0.0, -5.4, 1.2]), e1, u), lerp(centre, c1, u)


WIDE_EYE, WIDE_TGT = np.array([2.3, -2.9, 2.0]), np.array([0.1, -1.2, 1.15])     # boom reach-in, seen from outside
SEAT_EYE, SEAT_TGT = np.array([1.2, -0.12, 1.6]), np.array([0.25, -0.45, 0.85])  # above and in front of the seats
OVER_DOOR = np.array([1.1, -1.5, 2.15])                                          # arc over the open front door
SEAT_WIDE, SEAT_WIDE_TGT = SEAT_EYE + (SEAT_EYE - SEAT_TGT) * 0.55 + np.array([0, 0, 0.15]), SEAT_TGT + np.array([0, -0.1, 0.05])   # zoomed out


def camera(k, si, t):
    if si == 0:
        return orbit_cam(t)
    if si == 1:                                          # drive along the rail: track
        return track_cam(k)
    if si == 2:                                          # slow motion: move to the wide shot, hold it for the reach-in
        e, c = track_cam(k)
        u = smooth(min(1.0, t / 0.3))
        return lerp(e, WIDE_EYE, u), lerp(c, WIDE_TGT, u)
    if si == 3:                                          # cleaning starts: arc over the door into the seat view
        u = smooth(min(1.0, t / 0.6))
        return bezier(WIDE_EYE, OVER_DOOR, SEAT_EYE, u), lerp(WIDE_TGT, SEAT_TGT, u)
    if si == 4:                                          # fast cleaning: slow push in, then a slow zoom out at the end
        if t < 0.7:
            return SEAT_EYE + (SEAT_TGT - SEAT_EYE) * 0.08 * (t / 0.7), SEAT_TGT
        u = smooth((t - 0.7) / 0.3)
        return lerp(SEAT_EYE + (SEAT_TGT - SEAT_EYE) * 0.08, SEAT_WIDE, u), lerp(SEAT_TGT, SEAT_WIDE_TGT, u)
    e, c = track_cam(k)                                  # fold + retract: from the wide seat view out to the rail
    u = smooth(min(1.0, t / 0.5))
    return bezier(SEAT_WIDE, OVER_DOOR, e, u), lerp(SEAT_WIDE_TGT, c, u)


# whole camera path up front, then a Gaussian smoothing over time: no jitter can reach the video
CAM = np.array([np.r_[camera(k, si, t)] for k, _, si, t in timeline])
sig = max(1.0, fps / 3)
w = np.exp(-0.5 * (np.arange(-3 * int(sig), 3 * int(sig) + 1) / sig) ** 2)
w /= w.sum()
pad = len(w) // 2
CAMS = np.stack([np.convolve(np.pad(CAM[:, j], pad, mode="edge"), w, mode="valid") for j in range(6)], axis=1)


def set_robot(k):
    k0 = int(np.floor(k))
    k1 = min(k0 + 1, n_web - 1)
    a = k - k0
    for bi, (tr, o) in ops.items():
        p = POS[k0, bi] * (1 - a) + POS[k1, bi] * a
        q0, q1 = QUAT[k0, bi], QUAT[k1, bi]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = q0 * (1 - a) + q1 * a
        q /= np.linalg.norm(q)
        tr.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        o.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))


import omni.replicator.core as rep  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

# a plain USD camera moved by setting its transform each frame (rep.modify.pose per frame grows the Replicator graph
# and slows every later frame)
cam_prim = UsdGeom.Camera.Define(stage, "/World/CineCam")
cam_prim.CreateFocalLengthAttr(17.0)
cam_prim.CreateHorizontalApertureAttr(20.955)
cam_prim.CreateVerticalApertureAttr(20.955 * args.height / args.width)
cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 200.0))
cam_xf = UsdGeom.Xformable(cam_prim).AddTransformOp()


def place_camera(eye, tgt):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, tgt)), Gf.Vec3d(0, 0, 1))
    cam_xf.Set(view.GetInverse())


place_camera((0, 6, 2), (0, 0, 0.9))
rp = rep.create.render_product(str(cam_prim.GetPath()), (args.width, args.height))
an = rep.AnnotatorRegistry.get_annotator("rgb")
an.attach([rp])
os.makedirs(args.out, exist_ok=True)
try:
    font_big = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", int(args.height * 0.06))
    font_small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", int(args.height * 0.028))
except OSError:
    font_big = font_small = ImageFont.load_default()
for _ in range(60):
    app.update()

last_painted = -1
frames = timeline[:args.limit] if args.limit else timeline
for vi, (k, lab, si, t) in enumerate(frames):
    set_robot(k)
    painted = np.nonzero(face_first <= k)[0]
    if len(painted) != last_painted:
        fs = paint_f[painted] if len(painted) else paint_f[:1] * 0
        paint.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(fs)))
        paint.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(fs.ravel(), np.int32)))
        UsdGeom.PrimvarsAPI(paint).GetPrimvar("displayColor").Set(Vt.Vec3fArray([GREEN] * max(1, len(fs))))
        last_painted = len(painted)
    eye, tgt = CAMS[vi, :3], CAMS[vi, 3:]
    place_camera(eye, tgt)
    rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
    img = an.get_data()
    if img is None or getattr(img, "size", 0) == 0:
        continue
    im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8))
    if lab:                                              # speed mark, bottom centre
        d = ImageDraw.Draw(im)
        big = lab != "1x"
        f = font_big if big else font_small
        txt = (lab.replace("x", "\u00d7") + " speed") if big else "1\u00d7 real time (sim)"
        w = d.textlength(txt, font=f)
        x, y = (args.width - w) / 2, args.height * (0.86 if big else 0.92)
        pad = args.height * 0.012
        d.rounded_rectangle([x - 3 * pad, y - pad, x + w + 3 * pad, y + f.size * 1.25 + pad], radius=pad * 2,
                            fill=(12, 16, 22))
        d.text((x, y), txt, font=f, fill=(255, 226, 60) if big else (220, 226, 234))
    im.save(os.path.join(args.out, "%05d.png" % vi))
    if vi % 100 == 0:
        print("[cine] frame %d / %d (web %.1f, %s)" % (vi, len(frames), k, lab or "orbit"), flush=True)
print("[cine] done", len(frames), flush=True)
app.close()
