"""Stage 3: seat surfaces (cushion bottom, backrest) for the front seats, from the capture. Robot-agnostic.

Per seat: capture points in a seat box -> normals oriented into the traversable space -> keep visible points
(facing free space) -> label bottom (normal near +Z, cushion height) or back (normal near +X, i.e. facing the
dash, tilted up) -> keep the biggest connected cluster per label -> a Patch: a plane frame (u, v, n) fitted to
the cluster and a depth map w(u, v) on a 5 mm grid, taken as a high percentile of the points along n, so the patch
is the outermost fabric layer (what the nozzle meets). Crevice bands (bottom/back junction) are marked.

    python -m clean.surfaces        -> build/clean/surfaces_<scan>.npz + build/shots/clean_surfaces.png
"""
import os

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from clean import scene
from clean.config import CONFIG, REPO, path

SEATS = {                                                  # repo frame boxes (m): x, y, z
    'passenger': dict(x=(-0.50, 0.70), y=(-0.78, -0.08), z=(0.40, 1.45)),
    'driver': dict(x=(-0.50, 0.70), y=(0.08, 0.78), z=(0.40, 1.45)),
}
PART = dict(
    bottom=dict(nz_min=0.70, z=(0.55, 0.90), x=(-0.15, 0.70)),   # normal within ~45 deg of up, cushion height
    back=dict(nx_min=0.55, nz_max=0.75, z=(0.80, 1.45)),   # facing forward (+X), tilted up at most ~50 deg
)
GRID = 0.005
PCT = 97.0                                                 # outermost layer along the patch normal
CREVICE = 0.035                                            # m: band along the bottom/back junction, excluded


class Patch:
    def __init__(self, name, origin, U, V, N, w, mask, crevice):
        self.name, self.origin, self.U, self.V, self.N = name, origin, U, V, N
        self.w, self.mask, self.crevice = w, mask, crevice

    def point(self, i, j):
        """Grid cell (i along U, j along V) -> 3D point on the surface."""
        return self.origin + (i + 0.5) * GRID * self.U + (j + 0.5) * GRID * self.V + self.w[i, j] * self.N

    def points(self):
        ii, jj = np.nonzero(self.mask)
        return np.array([self.point(i, j) for i, j in zip(ii, jj)]), ii, jj

    def normals(self):
        """Surface normals from the depth map gradient (unit, pointing out of the seat)."""
        wf = ndimage.gaussian_filter(np.where(self.mask, self.w, np.nan_to_num(np.nanmean(self.w[self.mask]))), 2)
        gu, gv = np.gradient(wf, GRID)
        n = self.N[None, None, :] - gu[..., None] * self.U - gv[..., None] * self.V
        return n / np.linalg.norm(n, axis=2, keepdims=True)

    def area(self):
        return float(self.mask.sum() * GRID * GRID)


def oriented_normals(P, sp, k=24):
    """PCA normals, flipped to point into traversable space (the ESDF grows along them)."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k))
    n = np.asarray(pc.normals)
    ahead, behind = sp.esdf_at(P + 0.03 * n), sp.esdf_at(P - 0.03 * n)
    n[behind > ahead] *= -1
    vis = np.maximum(ahead, behind) > 0.02                 # the side it faces has free space
    return n, vis


def biggest_cluster(P, eps=0.02, min_pts=20):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    lab = np.asarray(pc.cluster_dbscan(eps=eps, min_points=min_pts))
    if (lab >= 0).sum() == 0:
        return np.zeros(len(P), bool)
    return lab == np.bincount(lab[lab >= 0]).argmax()


def make_patch(name, P, n):
    """Plane frame by PCA (N = mean normal), depth map along N on a GRID raster over the cluster's footprint."""
    N = n.mean(0)
    N /= np.linalg.norm(N)
    c = P.mean(0)
    # U: horizontal-ish axis across the seat (Y), V completes the frame
    U = np.cross(N, [1.0, 0, 0]) if abs(N[0]) < 0.9 else np.cross(N, [0, 0, 1.0])
    U /= np.linalg.norm(U)
    if U[1] < 0:
        U = -U
    V = np.cross(N, U)
    q = P - c
    u, vv, w = q @ U, q @ V, q @ N
    lo = np.array([u.min(), vv.min()])
    ij = np.floor((np.c_[u, vv] - lo) / GRID).astype(int)
    shape = tuple(ij.max(0) + 1)
    w_img = np.full(shape, np.nan)
    order = np.lexsort((w, ij[:, 1], ij[:, 0]))            # group by cell, ascending w
    ij, w = ij[order], w[order]
    key = ij[:, 0] * shape[1] + ij[:, 1]
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
    for a, b in zip(starts[:-1], starts[1:]):
        w_img[ij[a, 0], ij[a, 1]] = np.percentile(w[a:b], PCT)
    mask = ~np.isnan(w_img)
    # fill small holes (sparse fabric samples) and smooth the depth
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=2)
    filled = np.where(np.isnan(w_img), 0, w_img)
    wt = (~np.isnan(w_img)).astype(float)
    num = ndimage.gaussian_filter(filled * wt, 2)
    den = ndimage.gaussian_filter(wt, 2)
    w_s = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    w_s[~mask] = np.nan
    origin = c + lo[0] * U + lo[1] * V
    return Patch(name, origin, U, V, N, w_s, mask & ~np.isnan(w_s), np.zeros(shape, bool))


def mark_crevices(bottom, back):
    """Cells of either patch within CREVICE of the other patch (the bottom/back junction)."""
    for a, b in ((bottom, back), (back, bottom)):
        pa, ii, jj = a.points()
        pb, _, _ = b.points()
        d, _ = cKDTree(pb).query(pa)
        a.crevice[ii[d < CREVICE], jj[d < CREVICE]] = True


def cast(sp, O, D, tmax, hit=0.003, iters=200):
    """Sphere-trace rays O + t D (unit D) against the traversable space; returns (hit points, t, ok)."""
    t = np.zeros(len(O))
    ok = np.zeros(len(O), bool)
    live = np.ones(len(O), bool)
    for _ in range(iters):
        if not live.any():
            break
        P = O[live] + t[live, None] * D[live]
        d = sp.clearance(P)
        done = d < hit
        idx = np.nonzero(live)[0]
        ok[idx[done]] = True
        live[idx[done]] = False
        t[idx[~done]] += np.maximum(d[~done] - hit * 0.5, 0.0025)
        live &= t < tmax
    return O + t[:, None] * D, t, ok


def esdf_normal(sp, P, h=0.025):
    """Outward surface normal at P from the clearance gradient (evaluated just off the surface)."""
    g = np.zeros_like(P)
    for k in range(3):
        e = np.zeros(3); e[k] = h
        g[:, k] = sp.esdf_at(P + e) - sp.esdf_at(P - e)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def ray_part(sp, box, part):
    """Hits on one seat part: down-rays for the bottom, rays toward the backrest for the back.
    Returns hit points, normals, and the 2D ray-grid mask of accepted hits (largest connected region)."""
    if part == 'bottom':
        xs = np.arange(*PART['bottom']['x'], GRID)
        ys = np.arange(box['y'][0], box['y'][1], GRID)
        A, B = np.meshgrid(xs, ys, indexing='ij')
        O = np.c_[A.ravel(), B.ravel(), np.full(A.size, 1.45)]
        D = np.tile([0, 0, -1.0], (len(O), 1))
        tmax = 1.05
    else:
        d = -np.array([0.92, 0.0, 0.39])                    # toward a backrest reclined ~23 deg
        d /= np.linalg.norm(d)
        ys = np.arange(box['y'][0], box['y'][1], GRID)
        zs = np.arange(0.70, 1.45, GRID)
        A, B = np.meshgrid(ys, zs, indexing='ij')
        O = np.c_[np.full(A.size, 0.55), A.ravel(), B.ravel()]
        D = np.tile(d, (len(O), 1))
        tmax = 1.0
    H, t, ok = cast(sp, O, D, tmax)
    n = esdf_normal(sp, H - 0.006 * D)
    rule = PART[part]
    m = ok & (H[:, 2] > rule['z'][0]) & (H[:, 2] < rule['z'][1])
    m &= np.all([(H[:, i] > box[k][0]) & (H[:, i] < box[k][1]) for i, k in enumerate('xyz')], axis=0)
    if part == 'bottom':
        m &= n[:, 2] > rule['nz_min']
        m &= (H[:, 0] > rule['x'][0]) & (H[:, 0] < rule['x'][1])
    else:
        m &= (n[:, 0] > rule['nx_min']) & (n[:, 2] < rule['nz_max'])
    img = ndimage.binary_closing(m.reshape(A.shape), iterations=2)     # bridge normal noise on fabric
    img = ndimage.binary_opening(img, iterations=4)                     # cut necks to the console and trim
    lab, k = ndimage.label(img)
    if k == 0:
        return H[:0], n[:0]
    img = lab == (1 + np.argmax(ndimage.sum(img, lab, range(1, k + 1))))
    # depth consistency: drop neighbours at another depth (the console armrest sits ~13 cm above the cushion)
    tt = t.reshape(A.shape)
    med = np.median(tt[img])
    img &= np.abs(tt - med) < (0.06 if part == 'bottom' else 0.10)
    lab, k = ndimage.label(ndimage.binary_opening(img, iterations=2))
    if k == 0:
        return H[:0], n[:0]
    img = lab == (1 + np.argmax(ndimage.sum(img, lab, range(1, k + 1))))
    img = ndimage.binary_fill_holes(img)
    keep = img.ravel() & ok
    return H[keep], n[keep]


def extract(scan=None, cfg=CONFIG, log=print):
    sp = scene.load(scan, cfg)
    out = {}
    from clean import cabin
    cab = cabin.load(scan, cfg)
    for seat, box in SEATS.items():
        parts = {}
        ylim = None
        for part in ('bottom', 'back'):                   # bottom first: its width bounds the backrest
            H, n = ray_part(sp, box, part)
            keep = cabin.inside(H, cab, margin=0.015)     # inside the cabin: no door, door card or console spill
            if ylim is not None:
                keep &= (H[:, 1] > ylim[0] - 0.03) & (H[:, 1] < ylim[1] + 0.03)
            H, n = H[keep], n[keep]
            if part == 'bottom':
                ylim = (np.percentile(H[:, 1], 1), np.percentile(H[:, 1], 99))
            parts[part] = make_patch('%s_%s' % (seat, part), H, n)
        mark_crevices(parts['bottom'], parts['back'])
        for part, pt in parts.items():
            out['%s_%s' % (seat, part)] = pt
            log('%-18s area %.3f m^2 (%.3f after crevice band), normal %s' % (
                pt.name, pt.area(), (pt.mask & ~pt.crevice).sum() * GRID * GRID, np.round(pt.N, 2)))
    save(out, scan, cfg)
    return out


def save(patches, scan=None, cfg=CONFIG):
    scan = scan or cfg['scan']
    d = {}
    for k, p in patches.items():
        for a in ('origin', 'U', 'V', 'N', 'w', 'mask', 'crevice'):
            d['%s.%s' % (k, a)] = getattr(p, a)
    np.savez_compressed(path('surfaces_%s.npz' % scan), **d)


def load(scan=None, cfg=CONFIG):
    scan = scan or cfg['scan']
    f = path('surfaces_%s.npz' % scan)
    if not os.path.exists(f):
        return extract(scan, cfg)
    z = np.load(f)
    names = sorted({k.split('.')[0] for k in z.files})
    return {k: Patch(k, *(z['%s.%s' % (k, a)] for a in ('origin', 'U', 'V', 'N', 'w', 'mask', 'crevice')))
            for k in names}


def picture(patches, scan=None, cfg=CONFIG):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = scene.capture_points(scan, cfg)
    box = (P[:, 0] > -0.6) & (P[:, 0] < 0.8) & (np.abs(P[:, 1]) < 0.85) & (P[:, 2] > 0.35) & (P[:, 2] < 1.5)
    bg = P[box][::6]
    col = {'bottom': '#2f7de1', 'back': '#e8833a'}
    fig = plt.figure(figsize=(20, 9))
    views = [(25, -60, 'from the front passenger door, above'), (20, 200, 'from behind the seats'),
             (88, -90, 'top down')]
    for k, (el, az, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.scatter(bg[:, 0], bg[:, 1], bg[:, 2], s=0.2, c='#b9bec6', alpha=0.3)
        for name, p in patches.items():
            pts, ii, jj = p.points()
            cr = p.crevice[ii, jj]
            c = col[name.split('_')[1]]
            ax.scatter(*pts[~cr][::2].T, s=0.6, c=c)
            ax.scatter(*pts[cr][::2].T, s=0.6, c='#d62728')
        ax.set_title(title)
        ax.view_init(el, az)
        ax.set_box_aspect((1.4, 1.7, 1.15))
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    fig.suptitle('Seat surfaces: blue = cushion bottom, orange = backrest, red = crevice band (excluded)')
    plt.tight_layout()
    f = os.path.join(REPO, 'build', 'shots', 'clean_surfaces.png')
    os.makedirs(os.path.dirname(f), exist_ok=True)
    plt.savefig(f, dpi=65)
    print('saved', f)


if __name__ == '__main__':
    picture(extract())
