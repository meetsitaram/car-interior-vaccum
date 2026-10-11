"""Scaniverse SPZ splat -> NuRec USDZ for Isaac Sim (replaces x2-kitchen-sim's uncommitted 01a_spz_to_usdz.py).

    python cad/spz_to_nurec.py car_1                -> assets/scans/car_1/car_1_splat.usdz (+ car_1_splat_meta.json)
    python cad/spz_to_nurec.py car_1 --no-crop      (whole scene, garage and background included)
    python cad/spz_to_nurec.py rav41 --src rav41_shareable.spz --no-crop   (already cropped, plate painted out)

Format follows NVIDIA 3DGRUT's NuRec exporter (Apache-2.0, threedgrut/export/usd/nurec at e6f4552):
  - payload `<stem>.nurec` = gzip(level 0) of msgpack(3dgut-nrend template) with fp16 tensors:
    positions (N,3), rotations (N,4: w,x,y,z, 'normalize' activation), scales (N,3, log, 'exp'), densities (N,1,
    logit, 'sigmoid'), features_albedo (N,3: SH DC), features_specular (N,45: SH rest, coefficient-major with RGB
    interleaved - SPZ already stores it that way), n_active_features = SH degree;
  - gauss.usda: UsdVol.Volume /World/gauss with omni:nurec:isNuRecVolume, density + emissiveColor
    OmniNuRecFieldAsset fields pointing at the payload, extent / crop bounds, useProxyTransform = False so the
    Volume's own transform applies;
  - default.usda references gauss.usda; the .usdz is a ZIP_STORED archive with 64-byte aligned entries,
    default.usda first.
The splat keeps its scan coordinates (Y-up, as stored in the SPZ); the car alignment from params.json
(cad/scan.py to_repo: Z-up, nose +X, floor 0, car centred) is the Volume's transform, so positions, rotations
and SH stay exactly as reconstructed (no resampling, no SH rotation).
"""
import argparse
import gzip
import io
import json
import os
import struct
import sys
import tempfile
import zipfile

import msgpack
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan  # noqa: E402
import spz  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USDZ_ALIGN = 64
PAD_EXTRA_ID = 0x1986          # same scheme as 3DGRUT's _write_usdz_entry (any unused id works)
# crop box in the repo frame (m): the car with its open doors and a little floor around it
CROP = dict(x=(-2.6, 2.6), y=(-2.4, 2.4), z=(-0.05, 2.0))


def template(pos, rot, scl, den, alb, spec, deg):
    f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
    sd = {"._extra_state": {"obj_track_ids": {"gaussians": []}}}
    tensors = dict(positions=pos, rotations=rot, scales=scl, densities=den, features_albedo=alb,
                   features_specular=spec, extra_signal=np.zeros((len(pos), 0)))
    for k, v in tensors.items():
        sd[".gaussians_nodes.gaussians." + k] = f16(v).tobytes()
        sd[".gaussians_nodes.gaussians.%s.shape" % k] = list(v.shape)
    sd[".gaussians_nodes.gaussians.n_active_features"] = np.array([deg], np.int64).tobytes()
    sd[".gaussians_nodes.gaussians.n_active_features.shape"] = []
    cfg = {
        "layers": {"gaussians": {
            "name": "sh-gaussians", "device": "cuda", "density_activation": "sigmoid", "scale_activation": "exp",
            "rotation_activation": "normalize", "precision": 16,
            "particle": {"density_kernel_planar": False, "density_kernel_degree": 2,
                         "density_kernel_density_clamping": False, "density_kernel_min_response": 0.0113,
                         "radiance_sph_degree": 3},
            "transmittance_threshold": 0.001}},
        "renderer": {
            "name": "3dgut-nrend", "log_level": 3, "force_update": False, "update_step_train_batch_end": False,
            "per_ray_features": False, "global_z_order": False,
            "projection": {"n_rolling_shutter_iterations": 5, "ut_dim": 3, "ut_alpha": 1.0, "ut_beta": 2.0,
                           "ut_kappa": 0.0, "ut_require_all_sigma_points": False, "image_margin_factor": 0.1,
                           "min_projected_ray_radius": 0.5477225575051661},
            "culling": {"rect_bounding": True, "tight_opacity_bounding": True, "tile_based": True,
                        "near_clip_distance": 1e-8, "far_clip_distance": 3.402823466e38},
            "render": {"mode": "kbuffer", "k_buffer_size": 0}},
        "name": "gaussians_primitive",
        "appearance_embedding": {"name": "skip-appearance", "embedding_dim": 0, "device": "cuda"},
        "background": {"name": "skip-background", "device": "cuda", "composite_in_linear_space": False},
    }
    return {"nre_data": {"version": "0.2.576", "model": "nre", "config": cfg, "state_dict": sd}}


def payload_bytes(tpl):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=0) as f:
        f.write(msgpack.packb(tpl))
    return buf.getvalue()


def new_stage():
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateInMemory()
    st.SetMetadata("metersPerUnit", 1.0)
    st.SetMetadata("upAxis", "Z")
    st.SetTimeCodesPerSecond(24.0)
    UsdGeom.Xform.Define(st, "/World")
    st.SetMetadata("defaultPrim", "World")
    return st


def gauss_stage(nurec_name, pos_scan, M):
    """gauss.usda: one NuRec volume, positions in scan coordinates, M (scan -> repo) as its transform."""
    from pxr import Gf, Sdf, UsdVol
    st = new_stage()
    st.SetMetadataByDictKey("customLayerData", "renderSettings", {
        "rtx:rendermode": "RaytracedLighting", "rtx:directLighting:sampledLighting:samplesPerPixel": 8,
        "rtx:post:histogram:enabled": False, "rtx:post:registeredCompositing:invertToneMap": True,
        "rtx:post:registeredCompositing:invertColorCorrection": True, "rtx:material:enableRefraction": False,
        "rtx:post:tonemap:op": 2, "rtx:raytracing:fractionalCutoutOpacity": False,
        "rtx:matteObject:visibility:secondaryRays": True})
    lo, hi = pos_scan.min(0).astype(float), pos_scan.max(0).astype(float)
    vol = UsdVol.Volume.Define(st, "/World/gauss")
    prim = vol.GetPrim()
    vol.AddTransformOp().Set(Gf.Matrix4d(*M.T.flatten().tolist()))   # USD row-vector convention
    prim.CreateAttribute("omni:nurec:isNuRecVolume", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("omni:nurec:useProxyTransform", Sdf.ValueTypeNames.Bool).Set(False)
    fields = {}
    for name, ftype in (("density", "float"), ("emissiveColor", "float3")):
        path = "/World/gauss/%s_field" % ("density" if name == "density" else "emissive_color")
        f = st.DefinePrim(path, "OmniNuRecFieldAsset")
        vol.CreateFieldRelationship(name, path)
        f.CreateAttribute("filePath", Sdf.ValueTypeNames.Asset).Set("./" + nurec_name)
        f.CreateAttribute("fieldName", Sdf.ValueTypeNames.Token).Set(name)
        f.CreateAttribute("fieldDataType", Sdf.ValueTypeNames.Token).Set(ftype)
        f.CreateAttribute("fieldRole", Sdf.ValueTypeNames.Token).Set(name)
        fields[name] = f
    for k, row in (("ccmR", [1, 0, 0, 0]), ("ccmG", [0, 1, 0, 0]), ("ccmB", [0, 0, 1, 0])):
        fields["emissiveColor"].CreateAttribute("omni:nurec:" + k, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*row))
    prim.GetAttribute("extent").Set([lo.tolist(), hi.tolist()])
    prim.CreateAttribute("omni:nurec:offset", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3d(0, 0, 0))
    prim.CreateAttribute("omni:nurec:crop:minBounds", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3d(*lo))
    prim.CreateAttribute("omni:nurec:crop:maxBounds", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3d(*hi))
    prim.CreateRelationship("proxy")
    return st


def default_stage(gauss_name, gauss):
    from pxr import UsdUtils
    st = new_stage()
    _ = UsdUtils.CoalescingDiagnosticDelegate()           # silence the not-yet-resolvable reference
    st.OverridePrim("/World/gauss").GetReferences().AddReference(gauss_name)
    rs = gauss.GetRootLayer().customLayerData.get("renderSettings")
    if rs:
        st.SetMetadataByDictKey("customLayerData", "renderSettings", dict(rs))
    return st


def stage_bytes(st):
    with tempfile.NamedTemporaryFile(suffix=".usda", delete=False) as t:
        path = t.name
    st.GetRootLayer().Export(path)
    data = open(path, "rb").read()
    os.unlink(path)
    return data


def zip_entry(zf, name, data):
    off = zf.fp.tell() + 30 + len(name.encode())
    pad = (-off) % USDZ_ALIGN
    if 0 < pad < 4:
        pad += USDZ_ALIGN
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_STORED
    if pad:
        info.extra = struct.pack("<HH", PAD_EXTRA_ID, pad - 4) + b"\0" * (pad - 4)
    zf.writestr(info, data)


def convert(name, crop=True, min_alpha=0.01, out=None, src=None):
    d = os.path.join(REPO, "assets", "scans", name)
    src = src or name + ".spz"
    s = spz.read(os.path.join(d, src))
    params = json.load(open(os.path.join(d, "params.json"), encoding="utf-8"))
    # scans pinned with an explicit matrix (rav41: cad/rav41_web.py) carry it; car_1 is built from its parameters
    M = np.array(params["scan_to_repo"]) if "scan_to_repo" in params else scan.to_repo(params)
    xyz = s["xyz"].astype(np.float64)
    keep = s["alpha"] >= min_alpha
    if crop:
        r = xyz @ M[:3, :3].T + M[:3, 3]
        for i, k in enumerate("xyz"):
            keep &= (r[:, i] > CROP[k][0]) & (r[:, i] < CROP[k][1])
    s = spz.subset(s, keep)
    a = np.clip(s["alpha"], 1e-4, 1 - 1e-4)
    deg = s["sh_degree"]
    spec = s["sh"].reshape(len(a), -1) if s["sh"] is not None else np.zeros((len(a), 0))
    if spec.shape[1] < 45:                                 # NuRec template declares SH degree 3
        spec = np.concatenate([spec, np.zeros((len(a), 45 - spec.shape[1]))], 1)
    tpl = template(s["xyz"], s["quat"], s["log_scale"], np.log(a / (1 - a))[:, None], s["dc"], spec, deg)
    stem = os.path.splitext(os.path.basename(out))[0] if out else name + "_splat"
    out = out or os.path.join(d, stem + ".usdz")
    nurec_name = stem + ".nurec"
    g = gauss_stage(nurec_name, s["xyz"], M)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        zip_entry(zf, "default.usda", stage_bytes(default_stage("gauss.usda", g)))
        zip_entry(zf, nurec_name, payload_bytes(tpl))
        zip_entry(zf, "gauss.usda", stage_bytes(g))
    meta = dict(source=src, gaussians=int(len(a)), sh_degree=int(deg), cropped=crop, crop_box_m=CROP,
                min_alpha=min_alpha, transform_scan_to_repo=M.tolist(), usdz=os.path.basename(out),
                size_mb=round(os.path.getsize(out) / 1e6, 1))
    with open(os.path.join(d, stem + "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="car_1")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--min-alpha", type=float, default=0.01)
    ap.add_argument("--src", help="SPZ file in the scan folder (default <name>.spz), e.g. rav41_shareable.spz")
    a = ap.parse_args()
    print(json.dumps(convert(a.name, crop=not a.no_crop, min_alpha=a.min_alpha, src=a.src), indent=1))
