"""Realistic renders of the station around the scanned car: NuRec Gaussian splat in IsaacLab.

Same pipeline as x2-groot-vla's garagelab shots (scripts/garagelab_orbit_shot.py): the Scaniverse .spz becomes a
NuRec USDZ with x2-kitchen-sim/scripts/01a_spz_to_usdz.py and is loaded with UsdFileCfg under the approved
garagelab lighting (dome 300, key 300/40/3000). The splat is the photo-real layer; collision is not needed for a
render (the station poses were already checked against the scan mesh in MuJoCo).

Additions for the car:
  - the splat prim gets the car alignment from assets/scans/car_1/params.json (cad/scan.py: scan Y-up -> repo
    Z-up, yaw, centre, floor 0), unless --splat-in-world says the USDZ is already in the repo frame;
  - the station (portal frame, both big arms + YAMs + tools in their shell-checked poses) comes from
    isaac/station_meshes.npz as plain UsdGeom meshes with display colours;
  - views: a drone orbit plus fixed interior shots (cabin top with the roof hidden by a near clip, driver door,
    rear door, inside).

Run on the Isaac box (env_isaaclab python), from this repo's root:
    python ~/projects/x2-kitchen-sim/scripts/01a_spz_to_usdz.py assets/scans/car_1/car_1.spz ...   # -> car_1_splat.usdz
    /home/stickbot/miniconda3/envs/env_isaaclab/bin/python -u isaac/car_station_shot.py \
        --scene-usdz assets/scans/car_1/car_1_splat.usdz --out-dir /tmp/car_shots --headless --enable_cameras
    ffmpeg -framerate 24 -i /tmp/car_shots/orbit_%04d.png -c:v libx264 -crf 24 -pix_fmt yuv420p car_orbit.mp4

Not yet run: written on the Windows PC (no Isaac there). Check the first --probe frames for the splat alignment.
"""

import argparse
import functools
import json
import math
import os
import sys
import threading

print = functools.partial(print, flush=True)

from isaaclab.app import AppLauncher  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

parser = argparse.ArgumentParser(description="car + cleaning station NuRec shots")
parser.add_argument("--scene-usdz", type=str, required=True, help="car_1 NuRec splat USDZ")
parser.add_argument("--params", type=str, default=os.path.join(REPO, "assets/scans/car_1/params.json"))
parser.add_argument("--station", type=str, default=os.path.join(HERE, "station_meshes.npz"))
parser.add_argument("--splat-in-world", action="store_true",
                    help="the USDZ is already in the repo frame (skip the scan alignment)")
parser.add_argument("--out-dir", type=str, required=True)
parser.add_argument("--frames", type=int, default=240, help="orbit frames (240 @ 24 fps = 10 s)")
parser.add_argument("--probe", action="store_true", help="8 orbit frames + the fixed shots, fast")
parser.add_argument("--width", type=int, default=1600)
parser.add_argument("--height", type=int, default=900)
parser.add_argument("--accum", type=int, default=12)
parser.add_argument("--dome-intensity", type=float, default=300.0)
parser.add_argument("--key-light", type=float, nargs=3, default=[300.0, 40.0, 3000.0])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import UsdFileCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, Vt  # noqa: E402


def scan_to_repo(p):
    """Same 4x4 as cad/scan.py to_repo(): scan (Y-up, m) -> repo (Z-up, X nose, Y left, floor 0, centred)."""
    A = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    a = math.radians(p["yaw_deg"])
    R = np.eye(4)
    R[0, :2] = [math.cos(a), math.sin(a)]
    R[1, :2] = [-math.sin(a), math.cos(a)]
    T = np.eye(4)
    T[:3, 3] = [-p["centre_t"], -p["centre_w"], -p.get("ground", 0.0)]
    S = np.eye(4)
    S[2, 3] = -p["ground_zup"]
    return T @ R @ S @ A


def light_quat_from_azel(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    z = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.stack([x, y, z], axis=1)
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    return (float(w), float((m[2, 1] - m[1, 2]) / (4 * w)), float((m[0, 2] - m[2, 0]) / (4 * w)),
            float((m[1, 0] - m[0, 1]) / (4 * w)))


def add_station(stage, path):
    data = np.load(path)
    names = sorted({k.rsplit("_", 1)[0] for k in data.files})
    UsdGeom.Xform.Define(stage, "/World/Station")
    for n in names:
        v, f, c = data[n + "_v"], data[n + "_f"], data[n + "_c"]
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Station/{n}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(f.reshape(-1).tolist()))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, c))]))
        mesh.CreateDoubleSidedAttr(True)
    print(f"[car] station meshes: {names}")


# fixed shots: (name, eye xyz, look-at xyz) in the repo frame, metres
SHOTS = [
    ("cabin_top", (-0.35, -0.6, 3.2), (-0.35, 0.0, 0.6)),
    ("driver_door", (0.6, 2.4, 1.5), (0.1, 0.2, 0.75)),
    ("rear_door_R", (-1.0, -2.4, 1.5), (-0.7, -0.1, 0.75)),
    ("inside", (-1.25, 0.0, 1.15), (0.8, 0.0, 0.75)),
    ("drone", (-4.5, 4.5, 4.0), (0.0, 0.0, 0.8)),
]


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(dt=0.005, render_interval=4))
    stage = omni.usd.get_context().get_stage()

    scene_path = os.path.expanduser(args.scene_usdz)
    if not os.path.exists(scene_path):
        sys.exit(f"[car] splat not found: {scene_path}")
    UsdGeom.Xform.Define(stage, "/World/Car")
    UsdFileCfg(usd_path=scene_path).func("/World/Car/Splat", UsdFileCfg(usd_path=scene_path))
    if not args.splat_in_world:
        M = scan_to_repo(json.load(open(args.params)))
        xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Car"))
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()))      # USD matrices are row-vector (transposed)
        print("[car] splat aligned with", args.params)
    add_station(stage, args.station)

    dome = sim_utils.DomeLightCfg(intensity=args.dome_intensity, color=(0.92, 0.92, 0.88))
    dome.func("/World/DomeLight", dome)
    az, el, inten = args.key_light
    key = sim_utils.DistantLightCfg(intensity=inten, color=(1.0, 0.98, 0.94), angle=1.0)
    key.func("/World/KeyLight", key, orientation=light_quat_from_azel(az, el))
    fill = sim_utils.SphereLightCfg(intensity=inten * 0.12, radius=0.3, color=(0.95, 0.97, 1.0))
    fill.func("/World/FillLight", fill, translation=(0.0, 0.0, 2.2))      # inside the portal, lights the cabin

    cam = Camera(CameraCfg(prim_path="/World/ShotCam", width=args.width, height=args.height, data_types=["rgb"],
                           update_period=0.0, spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.05, 100.0))))
    sim.reset()
    for _ in range(60):
        sim.render()

    os.makedirs(args.out_dir, exist_ok=True)
    from PIL import Image

    def grab(eye, tgt, name):
        cam.set_world_poses_from_view(torch.tensor([eye], device=sim.device, dtype=torch.float32),
                                      torch.tensor([tgt], device=sim.device, dtype=torch.float32))
        for _ in range(args.accum):
            sim.render()
        cam.update(0.0)
        rgb = cam.data.output["rgb"][0].cpu().numpy()
        Image.fromarray(rgb[..., :3].astype(np.uint8)).save(os.path.join(args.out_dir, name + ".png"))

    for name, eye, tgt in SHOTS:
        grab(eye, tgt, name)
        print(f"[car] shot {name}")
    n = 8 if args.probe else args.frames
    for i in range(n):
        ang = math.radians(-90 + 360 * i / n)
        grab((4.2 * math.cos(ang), 3.2 * math.sin(ang), 2.6), (0.0, 0.0, 0.8), f"orbit_{i:04d}")
        if i % 20 == 0 or i == n - 1:
            print(f"[car] orbit {i + 1}/{n}")
    print(f"[car] DONE -> {os.path.abspath(args.out_dir)}")

    closer = threading.Thread(target=simulation_app.close, daemon=True)   # close() can hang with cameras
    closer.start()
    closer.join(timeout=20.0)
    os._exit(0)


if __name__ == "__main__":
    main()
