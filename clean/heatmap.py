"""Heat map of the car surfaces for the viewer (shown once the manipulator is inside the car).

Surface = the boundary of the traversable space (the planner's own constraint), as a mesh. Per vertex:
  grey   exterior surfaces (their free side is outside the cabin): reachable but of no interest
  yellow target surfaces the pipe can reach (cells verified by IK)
  orange interior surfaces within BUFFER_R of the targets: the arm works close to them, avoid as much as possible
  red    every other interior surface: never touch
The interior labels are scores (red 1, orange 0.55, yellow 0.15) smoothed over the surface with a Gaussian
(SIGMA) and mapped through a red-orange-yellow ramp, so the classes blend like a heat map.

    python -m clean.heatmap [R|L]   -> web/clean/heat.glb (vertex colours) + build/shots/clean_heatmap.png
"""
import json
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from clean import cells as CL
from clean import scene
from clean.config import CONFIG, REPO, path

BUFFER_R = 0.10
SIGMA = 0.02
TARGET_R = 0.02
FACES = 150000
ROOF_Z = 1.30
RAMP = [(0.0, (255, 226, 60)), (0.35, (255, 150, 30)), (0.7, (196, 64, 196)), (1.0, (112, 64, 214))]   # yellow, orange, magenta, violet (red car: no red for no-touch)
GREY = (92, 96, 104)


def ramp(s):
    s = np.clip(s, 0, 1)
    xs = [r[0] for r in RAMP]
    out = np.zeros((len(s), 3))
    for k in range(3):
        out[:, k] = np.interp(s, xs, [r[1][k] for r in RAMP])
    return out


def build(side='R', cfg=CONFIG, log=print):
    sp = scene.load(cfg=cfg)
    trav = sp.labels == scene.FREE
    # cabin = traversable space inside the upper-body footprint and below the roof lid (columns with a lid above)
    lid_cols = (sp.labels == scene.LID).any(2)
    foot = ndimage.binary_closing(lid_cols, iterations=4)
    cabin = trav & foot[:, :, None]
    # surface: marching cubes on the traversable mask, cropped to the car region
    m = ndimage.binary_dilation(lid_cols | (sp.labels == scene.OCC).any(2), iterations=20)
    vol = trav.astype(np.float32)
    vol[~m[:, :, None].repeat(vol.shape[2], 2)] = 1.0
    V, F, N, _ = measure.marching_cubes(ndimage.gaussian_filter(vol, 0.8), 0.5)
    V = sp.origin + (V + 0.5) * sp.voxel
    F = F[np.all(V[F][:, :, 2] > 0.03, axis=1)]                     # drop the floor
    mesh = trimesh.Trimesh(V, F, process=False)
    mesh.remove_unreferenced_vertices()
    import fast_simplification
    if len(mesh.faces) > FACES:
        v2, f2 = fast_simplification.simplify(mesh.vertices, mesh.faces, 1 - FACES / len(mesh.faces))
        mesh = trimesh.Trimesh(v2, f2, process=False)
    from clean import cabin as CB
    # phase-1 crop: nothing in front of the windshield base, nothing below the seat cushions' underside
    cab = CB.load()
    fc = mesh.vertices[mesh.faces].mean(1)
    crop = (fc[:, 0] < cab['x'][1]) & (fc[:, 2] > cab['z'][0])
    mesh = mesh.submesh([np.nonzero(crop)[0]], append=True)
    # drop artificial walls: faces whose blocked side is the roof lid (sealed glass) or never-seen space, with no
    # scanned material at the face
    vn = mesh.vertex_normals
    lid = np.zeros(len(mesh.vertices), bool)
    for dpt in (0.008, 0.016):
        for sgn in (1, -1):
            pr = mesh.vertices + sgn * dpt * vn
            ijk = np.clip(np.floor((pr - sp.origin) / sp.voxel).astype(int), 0, np.array(sp.labels.shape) - 1)
            lid |= np.isin(sp.labels[tuple(ijk.T)], (scene.LID, scene.UNKNOWN))   # imaginary walls: glass, unseen
    occ_near = np.zeros(len(mesh.vertices), bool)
    for dpt in (0.0, 0.008, -0.008):
        pr = mesh.vertices + dpt * vn
        ijk = np.clip(np.floor((pr - sp.origin) / sp.voxel).astype(int), 0, np.array(sp.labels.shape) - 1)
        occ_near |= sp.labels[tuple(ijk.T)] == scene.OCC
    fake = lid & ~occ_near
    keepf = fake[mesh.faces].sum(1) < 2
    mesh = mesh.submesh([np.nonzero(keepf)[0]], append=True)
    V = mesh.vertices
    n = mesh.vertex_normals
    # free side of each vertex: inside the cabin -> interior
    probe = V + 0.025 * n
    ijk = np.clip(np.floor((probe - sp.origin) / sp.voxel).astype(int), 0, np.array(trav.shape) - 1)
    probe2 = V - 0.025 * n
    ijk2 = np.clip(np.floor((probe2 - sp.origin) / sp.voxel).astype(int), 0, np.array(trav.shape) - 1)
    interior = CB.inside(V, cab)                    # the cabin model: doors, hood, engine bay, outside = exterior
    # targets: verified cells (all target cells if placements are missing)
    allc = CL.load(cfg)['cells']
    f = path('placements_%s_%s.json' % (cfg['run'], side))
    ids = set()
    if os.path.exists(f):
        for s_ in json.load(open(f))['spots']:
            ids |= set(s_['cells'])
    tc = np.array([c['p'] for c in allc if c['id'] in ids] or [c['p'] for c in allc])
    d_t, _ = cKDTree(tc).query(V)
    score = np.where(d_t < TARGET_R, 0.15, np.where(d_t < BUFFER_R, 0.55, 1.0))
    # Gaussian smoothing over the surface (neighbours within 3 sigma, interior vertices only)
    tree = cKDTree(V)
    sm = score.copy()
    iv = np.nonzero(interior)[0]
    nb = tree.query_ball_point(V[iv], 3 * SIGMA)
    for k, (i, js) in enumerate(zip(iv, nb)):
        js = np.array(js)
        js = js[interior[js]]
        w = np.exp(-np.sum((V[js] - V[i]) ** 2, 1) / (2 * SIGMA ** 2))
        sm[i] = (w * score[js]).sum() / w.sum()
    col = np.tile(np.array(GREY, float), (len(V), 1))
    col[interior] = ramp(sm[interior])
    rgba = np.c_[col, np.full(len(V), 255)].astype(np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=rgba)
    out = os.path.join(REPO, 'web', 'clean')
    os.makedirs(out, exist_ok=True)
    # two nodes: interior (heat colours, opaque) and exterior (the viewer draws it as a see-through grey shell)
    fin = interior[mesh.faces].sum(1) >= 2
    roof = fin & (mesh.vertices[mesh.faces][:, :, 2].mean(1) > ROOF_Z)       # headliner: out of scope, own node
    sc = trimesh.Scene()
    for name, sel in (('heat_interior', fin & ~roof), ('heat_roof', roof), ('heat_exterior', ~fin)):
        part = mesh.submesh([np.nonzero(sel)[0]], append=True)
        sc.add_geometry(part, node_name=name, geom_name=name)
    sc.export(os.path.join(out, 'heat.glb'))
    frac = dict(exterior=float(np.mean(~interior)), red=float(np.mean(interior & (sm > 0.75))),
                orange=float(np.mean(interior & (sm > 0.35) & (sm <= 0.75))), yellow=float(np.mean(interior & (sm <= 0.35))))
    log('heat map: %d vertices, %d faces; %s -> web/clean/heat.glb (%.1f MB)' % (
        len(V), len(mesh.faces), {k: '%.0f %%' % (100 * v) for k, v in frac.items()},
        os.path.getsize(os.path.join(out, 'heat.glb')) / 1e6))
    return mesh


def picture(mesh):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    V, F = mesh.vertices, mesh.faces
    c = mesh.visual.vertex_colors[:, :3] / 255.0
    sel = np.all((V[F][:, :, 0] > -0.8) & (V[F][:, :, 0] < 1.2) & (V[F][:, :, 1] < 0.1) & (V[F][:, :, 2] < 1.45), 1)
    tri = V[F[sel]]
    fc = c[F[sel]].mean(1)
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolors='none'))
    ax.set_xlim(-0.8, 1.2); ax.set_ylim(-1.2, 0.3); ax.set_zlim(0.2, 1.5)
    ax.set_box_aspect((2.0, 1.5, 1.3))
    ax.view_init(32, -62)
    ax.set_title('Heat map, passenger side of the cabin (roof cut at 1.45 m): red no-touch, orange buffer, yellow reachable target, grey exterior')
    f = os.path.join(REPO, 'build', 'shots', 'clean_heatmap.png')
    os.makedirs(os.path.dirname(f), exist_ok=True)
    plt.savefig(f, dpi=70)
    print('saved', f)


if __name__ == '__main__':
    picture(build(sys.argv[1] if len(sys.argv) > 1 else 'R'))
