"""Stages 1-2: the capture as a filtered obstacle cloud, and the traversable space the robot may occupy.

Traversable space = free voxels connected to the outside, where:
  - occupied voxels hold capture points (floaters filtered out), dilated by close_radius before the flood fill so
    small holes in the scanned surfaces do not let the fill leak into the seats or behind panels;
  - a roof lid blocks, inside the hull of the upper body (above body_z, inside |y| < body_y), every voxel above the highest occupied voxel of its
    column. Glass is invisible to the scan; the lid seals the windshield, rear glass and roof holes from above,
    while the open door gaps (under the roof rails) stay passable;
  - anything the fill does not reach (inside seats, behind trim, under closed panels) is unknown = blocked.
clearance(P) gives the distance from points P to the nearest blocked space: trilinear ESDF far away, exact KD-tree
distance (to capture points and to the centres of blocked-but-unoccupied boundary voxels) near surfaces.

    python -m clean.scene            # build build/clean/space_<scan>.npz + slice pictures
"""
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from clean.config import CONFIG, REPO, path

OCC, LID, UNKNOWN, FREE = 1, 2, 3, 4                     # voxel labels (FREE = traversable)


def capture_points(scan=None, cfg=CONFIG):
    """Stage 1: capture points in the repo frame (splat centres + mesh samples), floaters removed. Cached."""
    scan = scan or cfg['scan']
    out = path('points_%s.npy' % scan)
    if os.path.exists(out):
        return np.load(out)
    src = os.path.join(REPO, 'build', 'scan_%s_pts_v2.npy' % scan)        # cad/sim/rav41_cloud.py (scanshell cache)
    if not os.path.exists(src):                                            # fresh clone: build it from the repo files
        import subprocess
        import sys
        os.makedirs(os.path.dirname(src), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(REPO, 'cad', 'sim', '%s_cloud.py' % scan)], check=True)
    import open3d as o3d
    P = np.load(src)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    _, keep = pc.remove_statistical_outlier(nb_neighbors=cfg['space']['outlier_k'], std_ratio=cfg['space']['outlier_std'])
    P = P[np.asarray(keep)]
    np.save(out, P)
    return P


def _sphere(n):
    """n unit directions spread evenly over the sphere (Fibonacci)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def _viewpoints(full, lo, v, sp):
    """Where the phone may have been: a ring 0.5 m outside the car's footprint at several heights, plus spots in
    the door gaps just outside the body sides (people lean in)."""
    ring = ndimage.binary_dilation(full, iterations=int(round(0.5 / v)))
    edge = np.argwhere(ring & ~ndimage.binary_erosion(ring))
    c = edge.mean(0)
    ang = np.arctan2(edge[:, 1] - c[1], edge[:, 0] - c[0])
    edge = edge[np.argsort(ang)][::int(round(0.3 / v))]                     # every ~0.3 m along the ring
    xy = lo[:2] + (edge + 0.5) * v
    pts = [np.c_[xy, np.full(len(xy), z)] for z in sp['view_heights']]
    for side in (-1, 1):
        for x in sp['door_view_x']:
            for z in (0.9, 1.2):
                pts.append(np.array([[x, side * sp['door_view_y'], z]]))
    return np.vstack(pts)


try:
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def _cast(blocked, seen, origins, dirs, step, nmax):
        """March rays from each origin (voxel units) until they enter a blocked voxel; mark voxels passed."""
        sx, sy, sz = blocked.shape
        for k in prange(origins.shape[0] * dirs.shape[0]):
            o = origins[k // dirs.shape[0]]
            d = dirs[k % dirs.shape[0]]
            for s in range(nmax):
                t = s * step
                i = int(o[0] + d[0] * t)
                j = int(o[1] + d[1] * t)
                kz = int(o[2] + d[2] * t)
                if i < 0 or j < 0 or kz < 0 or i >= sx or j >= sy or kz >= sz:
                    break
                if blocked[i, j, kz]:
                    break
                seen[i, j, kz] = True
except ImportError:                                                         # pragma: no cover
    raise SystemExit('clean.scene needs numba for the visibility rays')


class Space:
    """Voxel labels + ESDF + near-field KD-tree. Robot-agnostic; robots query it with sphere centres."""

    def __init__(self, labels, esdf, origin, voxel, near_pts, cfg=CONFIG):
        self.labels, self.esdf, self.origin, self.voxel = labels, esdf, np.asarray(origin, float), voxel
        self.near = cKDTree(near_pts)
        self.near_pts = near_pts
        self.near_field = cfg['space']['near_field']
        self.zones = cfg['zones']

    # ---- build
    @classmethod
    def build(cls, P, cfg=CONFIG, log=print):
        sp = cfg['space']
        v = sp['voxel']
        lo = np.array([b[0] for b in sp['bounds']])
        shape = tuple(int(np.ceil((b[1] - b[0]) / v)) for b in sp['bounds'])
        t0 = time.time()
        ijk = np.floor((P - lo) / v).astype(np.int64)
        inb = np.all((ijk >= 0) & (ijk < shape), 1)
        occ = np.zeros(shape, bool)
        occ[tuple(ijk[inb].T)] = True
        occ[:, :, 0] = True                                                  # the floor
        r = int(round(sp['close_radius'] / v))
        ball = ndimage.generate_binary_structure(3, 1)
        closed = ndimage.binary_dilation(occ, ball, iterations=r)
        # roof lid: inside the hull of the upper body (above body_z, inside |y| < body_y: roof, glass, hood), block
        # everything above a column's highest occupied voxel when that top is above body_z (roof, dash under the
        # windshield, hood). Columns topping out lower (door sills) get no lid, so the door gaps stay open.
        from skimage.morphology import convex_hull_image
        kz = int(np.ceil((sp['car_floor_z'] - lo[2]) / v))
        kb = int(np.ceil((sp['body_z'] - lo[2]) / v))
        yc = lo[1] + (np.arange(shape[1]) + 0.5) * v
        upper = occ[:, :, kb:].any(2) & (np.abs(yc)[None, :] < sp['body_y'])
        upper = ndimage.binary_opening(upper, iterations=2)                  # floaters out
        foot = convex_hull_image(upper)
        car_occ = occ[:, :, kz:]
        has = car_occ.any(2)
        top = np.where(has, kz + car_occ.shape[2] - 1 - np.argmax(car_occ[:, :, ::-1], axis=2), -1)
        kk = np.arange(shape[2])[None, None, :]
        lid = (foot & (top >= kb))[:, :, None] & (kk > top[:, :, None])
        # visibility: inside the whole car's footprint (doors included), only space seen from where the phone could
        # have been counts as observed; outside it, open air is observed by definition
        full = convex_hull_image(ndimage.binary_opening(has, iterations=2))
        car_zone = ndimage.binary_dilation(full, iterations=int(round(0.10 / v)))
        seen = np.zeros(shape, bool)
        seen[~car_zone] = True
        origins = _viewpoints(full, lo, v, sp)
        dirs = _sphere(sp['rays_per_view'])
        _cast(closed | lid, seen, ((origins - lo) / v).astype(np.float64), dirs, 0.5, int(6.0 / v * 2))
        blocked = closed | lid | ~seen
        # flood fill from the grid boundary (outside the car) through unblocked voxels
        lab, n = ndimage.label(~blocked, structure=ball)
        edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                         lab[:, :, -1].ravel()]))
        outside = np.isin(lab, edge[edge > 0])
        del lab
        # undo the closing's erosion of free space: free voxels within r of the reached region, not occupied/lid
        trav = ndimage.binary_dilation(outside, ball, iterations=r) & ~occ & ~lid
        labels = np.full(shape, UNKNOWN, np.uint8)
        labels[occ] = OCC
        labels[lid & ~occ] = LID
        labels[trav] = FREE
        esdf = (ndimage.distance_transform_edt(trav) * v).astype(np.float32)
        # near-field set: capture points + centres of blocked, unoccupied voxels touching traversable space
        bnd = ~trav & ~occ & ndimage.binary_dilation(trav, ball)
        bc = lo + (np.argwhere(bnd) + 0.5) * v
        near = np.vstack([P[inb], bc])
        log('space %s voxels at %.0f mm: %.1f%% traversable, %.1f%% occupied, %.1f%% lid, %.1f%% unknown (%.0f s)' % (
            'x'.join(map(str, shape)), v * 1000, 100 * trav.mean(), 100 * occ.mean(), 100 * (lid & ~occ).mean(),
            100 * (labels == UNKNOWN).mean(), time.time() - t0))
        return cls(labels, esdf, lo, v, near, cfg)

    def save(self, f):
        np.savez_compressed(f, labels=self.labels, esdf=self.esdf.astype(np.float16), origin=self.origin,
                            voxel=self.voxel, near=self.near_pts.astype(np.float32))

    @classmethod
    def load(cls, f, cfg=CONFIG):
        z = np.load(f)
        return cls(z['labels'], z['esdf'].astype(np.float32), z['origin'], float(z['voxel']),
                   z['near'].astype(np.float64), cfg)

    # ---- queries (used on every FK/IK state)
    def esdf_at(self, P):
        """Trilinear ESDF (m); outside the grid: 1 m (free station space), below the floor: 0."""
        g = (np.asarray(P, float) - self.origin) / self.voxel - 0.5
        shape = np.array(self.esdf.shape)
        out = np.ones(len(g))
        inb = np.all((g >= 0) & (g <= shape - 1.001), 1)
        if inb.any():
            out[inb] = ndimage.map_coordinates(self.esdf, g[inb].T, order=1, mode='nearest')
        out[np.asarray(P)[:, 2] < self.origin[2]] = 0.0
        return out

    def clearance(self, P):
        """Distance (m) from each point to the nearest blocked space; 0 inside blocked space."""
        P = np.asarray(P, float)
        d = self.esdf_at(P)
        near = d < self.near_field
        if near.any():
            dk, _ = self.near.query(P[near], distance_upper_bound=self.near_field + self.voxel)
            dk = np.minimum(dk, self.near_field)
            inside = d[near] <= 0.0
            d[near] = np.where(inside, 0.0, dk)
        return d

    def clearance_grad(self, P, h=0.01):
        """(distance, unit direction of increasing distance) per point. Near surfaces the direction points away
        from the nearest capture/boundary point; farther out it is the ESDF gradient."""
        P = np.asarray(P, float)
        d = self.clearance(P)
        g = np.zeros_like(P)
        near = d < self.near_field
        if near.any():
            dk, ik = self.near.query(P[near])
            v = P[near] - self.near_pts[ik]
            g[near] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        far = ~near
        if far.any():
            for k in range(3):
                e = np.zeros(3); e[k] = h
                g[far, k] = self.esdf_at(P[far] + e) - self.esdf_at(P[far] - e)
            g[far] /= np.maximum(np.linalg.norm(g[far], axis=1, keepdims=True), 1e-9)
        return d, g

    def zone(self, d, tip=False):
        """0 forbidden, 1 buffer, 2 safe for distances d (after subtracting sphere radii)."""
        f = self.zones['forbidden_tip' if tip else 'forbidden_link']
        return np.where(d < f, 0, np.where(d < self.zones['buffer'], 1, 2))


def build(scan=None, cfg=CONFIG):
    scan = scan or cfg['scan']
    P = capture_points(scan, cfg)
    sp = Space.build(P, cfg)
    sp.save(path('space_%s.npz' % scan))
    return sp


def load(scan=None, cfg=CONFIG):
    scan = scan or cfg['scan']
    f = path('space_%s.npz' % scan)
    return Space.load(f, cfg) if os.path.exists(f) else build(scan, cfg)


if __name__ == '__main__':
    sys.exit(build() is None)
