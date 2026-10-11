"""Drone-shot renders of the station around the scanned car (MuJoCo, offscreen).

    python cad/sim/render_drone.py           -> build/shots/drone_*.png and build/shots/drone_orbit.gif

Each arm is put in a real, shell-checked working pose (reach.solve on a cabin point), then the camera flies high
oblique views and a slow orbit. Lighting / sky / floor are render-only additions to the station spec.
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export_mjcf as EX  # noqa: E402
import reach as R  # noqa: E402

OUT = os.path.join(EX.REPO, 'build', 'shots')
W, H = 1920, 1080
# side -> (cabin point m, surface normal, tool) for the pose shown
WORK = {'L': ((0.05, 0.40, 0.62), (0, 0, 1), 'vac_brush'), 'R': ((-0.75, -0.35, 0.62), (0, 0, 1), 'vac_brush')}


def dress(spec):
    """Sky, textured floor, soft key + fill lights, shadows: render only."""
    spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.62, 0.74, 0.90], rgb2=[0.95, 0.96, 0.98], width=512, height=3072)
    spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.55, 0.56, 0.58], rgb2=[0.50, 0.51, 0.53], width=512, height=512)
    mat = spec.add_material(name='floor_mat', texrepeat=[12, 12], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    for g in spec.geoms:
        if g.name == 'floor':
            g.material = 'floor_mat'
            g.size = [12, 12, 0.1]
    wb = spec.worldbody
    for l in list(spec.lights):
        spec.delete(l)
    wb.add_light(pos=[3, -4, 7], dir=[-0.35, 0.5, -1], diffuse=[0.85, 0.82, 0.78], specular=[0.2] * 3,
                 castshadow=True)
    wb.add_light(pos=[-4, 3, 6], dir=[0.5, -0.4, -1], diffuse=[0.35, 0.38, 0.45], castshadow=False)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.quality.shadowsize = 8192
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.map.znear = 0.01


def main():
    model, data, arms = R.load()
    rng = np.random.default_rng(1)
    qs = {}
    for side, (p, n, tool) in WORK.items():
        R.park(model, data, arms)
        r = R.solve(model, data, {side: arms[side]}, dict(p=list(p), n=list(n), tool=tool), rng, seeds=12)
        print(side, R.why(r), 'clearance %.0f mm' % (r['clear'] * 1000))
        qs[side] = (np.array(r['q']), tool, r['ok'])

    spec = EX.build()
    dress(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    ra = {s: R.Arm(m, s) for s in ('L', 'R')}
    for s, (q, tool, _) in qs.items():
        ra[s].set_tool(tool)
        d.qpos[ra[s].qadr] = q
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]                  # car, arms, frame (group 2), tools
    os.makedirs(OUT, exist_ok=True)
    shots = {'drone_high': ([0, 0, 0.7], 125, -48, 9.5), 'drone_low': ([0.2, 0, 0.8], 150, -24, 7.8),
             'drone_side_L': ([0, 0.4, 0.9], 95, -32, 6.2), 'drone_top': ([0, 0, 0.5], 90, -89.9, 10.0)}
    with mujoco.Renderer(m, H, W) as rd:
        for name, (la, az, el, dist) in shots.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = la, az, el, dist
            rd.update_scene(d, cam, opt)
            Image.fromarray(rd.render()).save(os.path.join(OUT, name + '.png'))
            print('saved', name)
    frames = []
    with mujoco.Renderer(m, 540, 960) as rd:
        for k in range(72):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0, 0, 0.7]
            cam.azimuth, cam.elevation, cam.distance = 90 + 5 * k, -38 + 8 * np.sin(k / 72 * 2 * np.pi), 9.0
            rd.update_scene(d, cam, opt)
            frames.append(Image.fromarray(rd.render()))
    frames[0].save(os.path.join(OUT, 'drone_orbit.gif'), save_all=True, append_images=frames[1:], duration=70, loop=0)
    print('saved drone_orbit.gif')


if __name__ == '__main__':
    main()
