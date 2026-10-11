"""Export the scene for the HTML viewer (web/index.html): web/scene.glb.

Nodes: 'scan' (textured car scan, cabin and exterior split at the body sides so the viewer can hide the outside),
'frame', 'arm_L', 'arm_R', 'tool_L', 'tool_R', and 'paths_L' / 'paths_R' (tool paths) when build/plan_scan.json
exists. Arms are in shell-checked working poses (render_drone.WORK). Units: metres, Z up (the viewer rotates).

    python cad/sim/export_web.py
"""
import json
import os
import sys

import mujoco
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402
import params as P  # noqa: E402
import reach as R  # noqa: E402
import render_drone as RD  # noqa: E402

WEB = os.path.join(EX.REPO, 'web')
# arm colours: actuators black, YAM red, the big arm's connecting structure black (a touch lighter)
COL = {'frame': [36, 80, 140, 255], 'arm': [34, 35, 38, 255], 'actuator': [12, 12, 13, 255],
       'yam': [196, 22, 36, 255],
       'tool': [60, 110, 230, 255], 'pathL': [40, 220, 90, 255], 'pathR': [240, 150, 30, 255]}


def geom_mesh(m, d, g):
    t, size = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        mesh = trimesh.Trimesh(v.copy(), f.copy(), process=False)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=24)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[12, 12])
    else:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    mesh.apply_transform(T)
    return mesh


def colored(meshes, rgba):
    if not meshes:
        return None
    mm = trimesh.util.concatenate(meshes)
    mm.visual = trimesh.visual.ColorVisuals(mm, face_colors=np.tile(rgba, (len(mm.faces), 1)))
    return mm


def main():
    model, data, arms = R.load()
    rng = np.random.default_rng(1)
    qs = {}
    for side, (p, n, tool) in RD.WORK.items():
        for attempt in range(6):                          # the IK search is randomised: retry until it lands
            R.park(model, data, arms)
            r = R.solve(model, data, {side: arms[side]}, dict(p=list(p), n=list(n), tool=tool), rng, seeds=12)
            if r['ok']:
                break
        if not r['ok']:
            raise SystemExit('%s: no shell-clear working pose found (%s)' % (side, R.why(r)))
        qs[side] = (np.array(r['q']), tool)
        print(side, R.why(r), 'clearance %.0f mm' % (r['clear'] * 1000))
    for s, (q, tool) in qs.items():
        arms[s].set_tool(tool)
        data.qpos[arms[s].qadr] = q
    mujoco.mj_forward(model, data)

    scene = trimesh.Scene()
    # scan, split into cabin (inside the body sides, below the roof) and exterior/doors
    name = P.CAR_SOURCE.split(':', 1)[1]
    sdir = os.path.join(EX.REPO, 'assets', 'scans', name, 'aligned')
    meta = json.load(open(os.path.join(EX.REPO, 'assets', 'scans', name, 'params.json'), encoding='utf-8'))
    hw = meta['width'] / 2
    for part in meta['parts']:
        mesh = trimesh.load(os.path.join(sdir, part['mesh']), force='mesh')
        c = mesh.triangles_center
        cab = (np.abs(c[:, 1]) < hw - 0.06) & (c[:, 0] > -meta['length'] / 2 + 0.25) & (c[:, 0] < 1.15)
        for tag, sel in (('cabin', cab), ('exterior', ~cab)):
            idx = np.nonzero(sel)[0]
            if len(idx):
                scene.add_geometry(mesh.submesh([idx], append=True), node_name='scan_%s_%s' % (tag, part['mesh'][:-4]),
                                   geom_name='scan_%s_%s' % (tag, part['mesh'][:-4]))
    groups = {k: [] for k in ('frame', 'arm_L', 'arm_R', 'actuator_L', 'actuator_R', 'yam_L', 'yam_R',
                              'tool_L', 'tool_R')}
    for g in range(model.ngeom):
        nm = model.geom(g).name
        body = model.body(model.geom_bodyid[g]).name
        if nm.startswith('scan_') or nm == 'floor':
            continue
        if model.geom_group[g] == 2:
            key = 'frame'
        elif body.endswith(('_L', '_R')) or body.startswith(('L_', 'R_')):
            side = 'L' if body.endswith('_L') or body.startswith('L_') else 'R'
            if model.geom_group[g] == 3 or nm.startswith('shaft'):
                key = 'tool_' + side
            elif body.startswith(side + '_'):
                key = 'yam_' + side                       # the YAM's links
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                key = 'actuator_' + side                  # rail / column drive motors, boom yaw drive
            else:
                key = 'arm_' + side                       # carriage, bearing block, Z column, boom, mount plate
        else:
            continue
        mesh = geom_mesh(model, data, g)
        if mesh is not None:
            groups[key].append(mesh)
    for key, ms in groups.items():
        col = COL[key.split('_')[0]]
        mm = colored(ms, col)
        if mm is not None:
            scene.add_geometry(mm, node_name=key, geom_name=key)
    # tool paths from the latest scan coverage plan, if any
    plan_p = os.path.join(EX.REPO, 'build', 'plan_scan.json')
    if os.path.exists(plan_p):
        import coverage_path as CP
        plan = json.load(open(plan_p, encoding='utf-8'))
        for side in ('L', 'R'):
            tubes = []
            for pr in plan:
                if pr.get('side') != side:
                    continue
                arms[side].set_tool(pr['tool'])
                for sg in pr['segs']:
                    if sg['kind'] != 'clean' or len(sg['q']) < 2:
                        continue
                    pts = np.array([CP.tip_of(R, model, data, arms[side], q) for q in sg['q']]) / 1000
                    for a, b in zip(pts[:-1], pts[1:]):
                        if np.linalg.norm(b - a) > 1e-3:
                            tubes.append(trimesh.creation.cylinder(radius=0.004, segment=[a, b], sections=6))
            mm = colored(tubes, COL['path' + side])
            if mm is not None:
                scene.add_geometry(mm, node_name='paths_' + side, geom_name='paths_' + side)
                print('paths', side, len(tubes), 'segments')
    os.makedirs(WEB, exist_ok=True)
    out = os.path.join(WEB, 'scene.glb')
    scene.export(out)
    print(out, round(os.path.getsize(out) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
