"""Safety shell against a scanned car: arm surface points vs the scan's surface points (KD-tree).

A scan is an open, noisy surface (holes, floating fragments), so convex decompositions fill the cabin air
(LESSONS.md). Instead:
  - the car is a dense point sampling of the aligned scan mesh (SCAN_STEP spacing), in a cKDTree;
  - every shell geom of an arm (carriage, mast, boom, YAM link meshes, tool shaft) is covered by surface points
    ARM_STEP apart, stored in the geom's frame;
  - distance of the arm to the car = min over arm points of (nearest scan point distance) - 0.75 ARM_STEP, i.e.
    the spacing is charged against the clearance so nothing can slip between samples. Floating fragments count
    as car: conservative.
Contacts come back as (world point on the arm, body id, push direction, distance), the same shape the IK in
reach.py uses for MuJoCo contacts.
"""
import json
import os

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

SCAN_STEP = 0.006        # m between scan samples
ARM_STEP = 0.020         # m between arm samples
PAD_STEP = 0.005         # m between samples on the tool's working end
PAD_CLEAR = 0.002        # m: the working end may come this close to the surface, never into it
STANDOFF = 0.008         # m: contact targets sit this far off the real surface (bristle / pad compliance)
# splat Gaussians that count as surface: solid and small (floaters and big soft blobs are left out)
SPLAT_MIN_ALPHA, SPLAT_MAX_SCALE = 0.35, 0.02
CROP = dict(x=(-2.6, 2.6), y=(-2.4, 2.4), z=(0.02, 2.0))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def scan_mesh(name):
    d = os.path.join(REPO, 'assets', 'scans', name, 'aligned')
    meta = json.load(open(os.path.join(REPO, 'assets', 'scans', name, 'params.json'), encoding='utf-8'))
    return trimesh.util.concatenate([trimesh.load(os.path.join(d, p['mesh']), force='mesh') for p in meta['parts']])


def splat_points(name):
    """Centres of the solid, small Gaussians of the scan's splat, in the repo frame (m): the surface you see."""
    import sys
    sys.path.insert(0, os.path.join(REPO, 'cad'))
    import scan
    import spz
    path = os.path.join(REPO, 'assets', 'scans', name, name + '.spz')
    if not os.path.exists(path):
        return np.zeros((0, 3))
    s = spz.read(path)
    M = scan.to_repo(json.load(open(os.path.join(REPO, 'assets', 'scans', name, 'params.json'), encoding='utf-8')))
    keep = (s['alpha'] >= SPLAT_MIN_ALPHA) & (np.exp(s['log_scale'].max(1)) <= SPLAT_MAX_SCALE)
    r = s['xyz'][keep].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    inb = np.all([(r[:, i] > CROP[k][0]) & (r[:, i] < CROP[k][1]) for i, k in enumerate('xyz')], axis=0)
    return r[inb]


def scan_points(name):
    """Collision cloud = scan mesh samples + splat Gaussian centres (what the viewer shows)."""
    cache = os.path.join(REPO, 'build', 'scan_%s_pts_v2.npy' % name)
    if os.path.exists(cache):
        return np.load(cache)
    m = scan_mesh(name)
    n = int(m.area / SCAN_STEP ** 2)
    pts, _ = trimesh.sample.sample_surface_even(m, n, radius=SCAN_STEP * 0.7)
    pts = pts[pts[:, 2] > 0.02]                       # the floor is the MuJoCo plane, not the scan
    pts = np.vstack([pts, splat_points(name)])
    np.save(cache, pts)
    return pts


def geom_points(model, g, step=ARM_STEP):
    """Surface points of geom g in its own frame."""
    t, size = model.geom_type[g], model.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        f = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
        m = trimesh.Trimesh(v, f, process=False)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        m = trimesh.creation.box(extents=2 * size)
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        m = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        m = trimesh.creation.capsule(radius=size[0], height=2 * size[1])
    else:
        return np.zeros((0, 3))
    n = max(8, int(m.area / step ** 2))
    pts, _ = trimesh.sample.sample_surface_even(m, 2 * n, radius=step * 0.5)
    return np.vstack([pts, m.vertices]) if len(m.vertices) < 64 else pts


class ScanShell:
    """Entries per arm: (geom, body, local points, offset). offset turns each geom's own rule into the common
    test 'reported distance >= reach.CLEAR': shell geoms need CLEAR after charging their sampling gap; the tool's
    working end needs only PAD_CLEAR (it brushes the surface but must not sink into it)."""

    def __init__(self, model, name, arms, clear=0.030):
        self.tree = cKDTree(scan_points(name))
        self.clear = clear
        self.pts = {}
        for side, arm in arms.items():
            lst = []
            for g in range(model.ngeom):
                if model.geom_contype[g] == 2 and model.geom_bodyid[g] in arm.bodies:
                    lp = geom_points(model, g)
                    if len(lp):
                        lst.append((g, model.geom_bodyid[g], lp, -ARM_STEP * 0.75))
            lst.append(self._pad_entry(model, arm))
            self.pts[side] = lst

    def _pad_entry(self, model, arm):
        g = arm.pad
        return (g, model.geom_bodyid[g], geom_points(model, g, PAD_STEP),
                -PAD_STEP * 0.75 - PAD_CLEAR + self.clear)

    def resize_shaft(self, model, arm):
        """Re-sample the tool shaft and working end after reach.Arm.set_tool changed them."""
        lst = self.pts[arm.side]
        for i, e in enumerate(lst):
            if e[0] == arm.shaft:
                lst[i] = (e[0], e[1], geom_points(model, e[0]), e[3])
            elif e[0] == arm.pad:
                lst[i] = self._pad_entry(model, arm)

    def snap(self, p, n, radius=0.035, span=0.15, pct=95):
        """Contact target on the real surface: the outermost dense layer of scan/splat points along the normal n
        within `radius` of the line through p, plus STANDOFF. p unchanged if nothing is found there."""
        p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
        idx = self.tree.query_ball_point(p, span + radius)
        if not idx:
            return p
        q = self.tree.data[idx] - p
        t = q @ n
        lateral = np.linalg.norm(q - np.outer(t, n), axis=1)
        sel = (lateral < radius) & (np.abs(t) < span)
        if sel.sum() < 8:
            return p
        top = np.percentile(t[sel], pct)                # outermost layer, robust to a few floaters
        return p + n * (top + STANDOFF)

    def contacts(self, model, data, arm, within):
        """Arm points closer than `within` (m, after charging ARM_STEP / 2): list of (pos, body, push, dist),
        and the overall minimum distance."""
        out, dmin = [], 1.0
        allw, meta = [], []
        offs = []
        for g, b, lp, off in self.pts[arm.side]:
            R = data.geom_xmat[g].reshape(3, 3)
            allw.append(lp @ R.T + data.geom_xpos[g])
            meta.append(np.full(len(lp), b))
            offs.append(np.full(len(lp), off))
        W = np.vstack(allw)
        B = np.concatenate(meta)
        O = np.concatenate(offs)
        d, idx = self.tree.query(W, distance_upper_bound=within + 0.08)
        d = d + O                                     # per-geom rule folded into the common clearance test
        if np.isfinite(d).any():
            dmin = float(np.nanmin(np.where(np.isfinite(d), d, np.nan)))
        close = np.nonzero(d < within)[0]
        if len(close):
            # a few worst points per body are enough for the IK rows
            order = close[np.argsort(d[close])]
            seen = {}
            for i in order:
                if seen.get(B[i], 0) >= 3:
                    continue
                seen[B[i]] = seen.get(B[i], 0) + 1
                q = self.tree.data[idx[i]]
                push = W[i] - q
                nrm = np.linalg.norm(push)
                out.append((W[i], int(B[i]), push / nrm if nrm > 1e-9 else np.array([0, 0, 1.0]), float(d[i])))
        return dmin, out
