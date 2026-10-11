"""Camera helpers: named views (target mm, eye direction, extent mm, perspective) and PNGs into build/shots."""
import os
import time

import adsk.core

import fxlib as fx

SHOTS = os.path.join(fx.REPO, 'build', 'shots')

VIEWS = {
    'overview': ([0, 0, 1100], [1.0, 1.3, 0.8], 7600, True),
    'side_L': ([0, 0, 1100], [0, 1, 0.12], 6600, False),
    'front': ([0, 0, 1100], [1, 0, 0.05], 3600, False),
    'top': ([0, 0, 0], [0, 0, 1], 6600, False),
    'cabin_L': ([0, 300, 800], [0.35, 1.0, 0.55], 2600, True),
    'cabin_R': ([-400, -300, 800], [-0.35, -1.0, 0.55], 2600, True),
    'dock_L': ([2540, 1150, 1000], [0.3, 1.0, 0.5], 1500, True),
}


def _unit(v):
    n = sum(c * c for c in v) ** 0.5
    return [c / n for c in v]


def camera(target, eye_dir, extent, persp=False):
    """Type and field first, assign, then eye/target and assign again (Fusion moves the eye when the field changes)."""
    vp = fx.app.activeViewport
    t = [c / 10 for c in target]
    d = _unit(eye_dir)
    dist = extent / 10 * (1.3 if persp else 3.0)
    cam = vp.camera
    cam.isFitView = False
    cam.cameraType = (adsk.core.CameraTypes.PerspectiveCameraType if persp
                      else adsk.core.CameraTypes.OrthographicCameraType)
    if persp:
        cam.perspectiveAngle = 0.75
    vp.camera = cam
    adsk.doEvents()
    cam = vp.camera
    cam.target = adsk.core.Point3D.create(*t)
    cam.eye = adsk.core.Point3D.create(*[t[i] + d[i] * dist for i in range(3)])
    cam.upVector = adsk.core.Vector3D.create(*([0, 0, 1] if abs(d[2]) < 0.99 else [1, 0, 0]))
    if not persp:
        cam.viewExtents = extent / 10
    vp.camera = cam
    vp.refresh()
    return vp


def shot(name, w=1600, h=1000):
    fx.init()
    camera(*VIEWS[name])
    t0 = time.time()
    while time.time() - t0 < 1.0:
        adsk.doEvents()
        time.sleep(0.05)
    os.makedirs(SHOTS, exist_ok=True)
    path = os.path.join(SHOTS, name + '.png')
    fx.app.activeViewport.saveAsImageFile(path, w, h)
    return path


def show(hide=()):
    """Light every stage/unit except those whose 'stage' or 'stage/unit' path starts with one of `hide`."""
    fx.init()
    top = fx.top_occurrence(create=False)
    for o in top.component.occurrences:
        o.isLightBulbOn = not any(o.component.name.startswith(h) for h in hide)
        for u in o.component.occurrences:
            u.isLightBulbOn = not any((o.component.name + '/' + u.component.name).startswith(h) for h in hide)
