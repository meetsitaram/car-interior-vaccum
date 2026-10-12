"""Inputs for the Isaac Sim render of the cleaning run (isaac/render_clean.py), from the web export:

  assets/scans/<scan>/<scan>_heat_render.spz + _splat.usdz   exterior splat parts + heat-tinted cabin -> NuRec
  build/clean/render/meshes.npz    per moving body (and the static frame): vertices (body frame), faces, face rgb
                                   (render look: orange striped boom, I2RT black / white YAM)
  build/clean/render/motion.npz    per web frame: body positions + quaternions (w x y z), fps
  build/clean/render/paint.npz     paint overlay vertices, faces, first web frame painted per vertex

    python -m clean.render_prep
"""
import json
import os
import sys

import numpy as np
import trimesh

from clean.config import CONFIG, REPO, path

WEB = os.path.join(REPO, 'web', 'clean')


PAINT_LIFT = 0.012          # m: the paint overlay sits above the splat's fuzzy fabric layer, or it shows patchily
YAM_BLACK, YAM_WHITE, YAM_CAP = np.array([28, 28, 30], np.uint8), np.array([238, 240, 243], np.uint8), 0.06


def render_colors(name, V, F, C):
    """Render look per body: crane-orange striped telescopic boom (subdivided so the stripes show), and the YAM in
    the I2RT style: black joints, wrist and base plate, white long links (link2, link3) with black caps."""
    from clean.paint import boom_face_colors
    if boom_face_colors(name, V, F) is not None:
        V, F, idx = trimesh.remesh.subdivide_to_size(V, F, max_edge=0.03, max_iter=12, return_index=True)
        C = C[idx].copy()
        col, on = boom_face_colors(name, V, F)
        C[on] = col[on, :3]
    elif name.startswith(('R_', 'L_')):
        C = np.tile(YAM_BLACK, (len(F), 1))
        if name.endswith(('link2', 'link3')):
            X = V - V.mean(0)
            ax = np.linalg.svd(X, full_matrices=False)[2][0]           # the link's long axis
            t, tv = (V[F].mean(1) - V.mean(0)) @ ax, X @ ax
            C[(t > tv.min() + YAM_CAP) & (t < tv.max() - YAM_CAP)] = YAM_WHITE
    return V, F, C


def main(cfg=CONFIG):
    out = path('render')
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.join(REPO, 'cad'))
    import spz
    import spz_to_nurec
    # splat: exterior parts + heat-tinted cabin, all in scan coordinates (the NuRec volume carries scan_to_repo)
    parts = [spz.read(os.path.join(WEB, n + '.spz')) for n in ('ext_front', 'ext_mid', 'ext_rear', 'ext_roof', 'cabin_heat')]
    s = {k: (np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k], np.ndarray) else parts[0][k]) for k in parts[0]}
    s['n'], s['sh'], s['sh_degree'] = len(s['xyz']), None, 0
    src = '%s_heat_render.spz' % cfg['scan']
    spz.write(os.path.join(REPO, 'assets', 'scans', cfg['scan'], src), s)
    meta = spz_to_nurec.convert(cfg['scan'], crop=False, src=src, out=os.path.join(
        REPO, 'assets', 'scans', cfg['scan'], '%s_heat_render.usdz' % cfg['scan']))
    print('splat:', meta['gaussians'], 'Gaussians ->', meta['usdz'], meta['size_mb'], 'MB')
    # meshes per body, in body frames
    sc = trimesh.load(os.path.join(WEB, 'anim_links.glb'), force='scene')
    names, V, F, C = [], [], [], []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        m = sc.geometry[gname].copy()
        if node == 'frame':
            m.apply_transform(T)                              # static frame: bake its placement
        v, f_, c = np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.visual.face_colors[:, :3], np.uint8)
        v, f_, c = render_colors(node, v, f_, c)
        names.append(node)
        V.append(v.astype(np.float32))
        F.append(f_.astype(np.int32))
        C.append(c)
    np.savez_compressed(os.path.join(out, 'meshes.npz'), names=np.array(names),
                        **{'v%d' % i: v for i, v in enumerate(V)}, **{'f%d' % i: f for i, f in enumerate(F)},
                        **{'c%d' % i: c for i, c in enumerate(C)})
    mj = json.load(open(os.path.join(WEB, 'anim_motion.json')))
    arr = np.fromfile(os.path.join(WEB, 'anim_motion.bin'), np.float32).reshape(mj['n_frames'], mj['stride'])
    nb = len(mj['bodies'])
    pose = arr[:, :nb * 7].reshape(-1, nb, 7)
    np.savez_compressed(os.path.join(out, 'motion.npz'), bodies=np.array(mj['bodies']), pos=pose[:, :, :3],
                        quat=pose[:, :, 3:], fps=mj['fps'], marks=json.dumps(mj.get('marks', [])),
                        interior=mj.get('interior_frame', 0), exit=mj.get('exit_frame', mj['n_frames']))
    # paint overlay
    ps = trimesh.load(os.path.join(WEB, 'paint.glb'), force='scene')
    PV, PF, off = [], [], 0
    for node in sorted(ps.graph.nodes_geometry):          # same order as paint_first (clean.paint: sorted patches)
        T, gname = ps.graph[node]
        g = ps.geometry[gname].copy()
        g.apply_transform(T)
        n = np.array(g.vertex_normals)
        n[n[:, 2] < -0.2] *= -1                                # normals toward the cabin
        PV.append((np.asarray(g.vertices) + PAINT_LIFT * n).astype(np.float32))   # above the splat's fabric fuzz
        PF.append(np.asarray(g.faces, np.int32) + off)
        off += len(g.vertices)
    first = np.fromfile(os.path.join(WEB, 'paint_first.bin'), np.float32)
    np.savez_compressed(os.path.join(out, 'paint.npz'), v=np.vstack(PV), f=np.vstack(PF), first=first)
    print('meshes %d bodies, motion %d frames at %s fps, paint %d vertices' % (len(names), len(pose), mj['fps'], len(first)))


if __name__ == '__main__':
    main()
