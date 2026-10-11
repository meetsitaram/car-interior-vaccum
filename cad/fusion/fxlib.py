"""Fusion-side helpers (trimmed from loco-manip-apparatus/cad/fusion/fxlib.py). Inputs are repo millimetres.

Frame: mm, X forward, Y left, Z up, floor Z = 0. Fusion is Z-up too, so the top component has no rotation; the
only conversion is mm -> cm (P(), matrix()).
"""
import os

import adsk.core
import adsk.fusion

REPO = r'C:\Users\PC\projects\car-interior-vaccum'
DOC = 'Car interior cleaning station'
TOP = 'Station'                                            # must differ from the document (root) name

app = None
design = None


def init():
    global app, design
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    return design


def P(p):
    return adsk.core.Point3D.create(p[0] / 10.0, p[1] / 10.0, p[2] / 10.0)


def V(v):
    return adsk.core.Vector3D.create(v[0], v[1], v[2])


def matrix(R=None, t=(0, 0, 0)):
    m = adsk.core.Matrix3D.create()
    if R is not None:
        cols = [[R[0][j], R[1][j], R[2][j]] for j in range(3)]
        m.setWithCoordinateSystem(P(t), *[V(c) for c in cols])
    else:
        m.translation = V([t[0] / 10.0, t[1] / 10.0, t[2] / 10.0])
    return m


def snapshot():
    if design.snapshots.hasPendingSnapshot:
        design.snapshots.add()


def top_occurrence(create=True):
    root = design.rootComponent
    for o in root.occurrences:
        if o.component.name == TOP:
            return o
    if not create:
        return None
    occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occ.component.name = TOP
    return occ


def child(parent, name):
    for o in parent.occurrences:
        if o.component.name == name:
            return o.component
    occ = parent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occ.component.name = name
    return occ.component


def world_bbox(bodies, occ):
    """Bounding box in root space (mm), from a tessellation (boundingBox can be stale or short)."""
    lo, hi = [1e9] * 3, [-1e9] * 3
    for b in bodies:
        proxy = b.createForAssemblyContext(occ) if occ else b
        calc = proxy.meshManager.createMeshCalculator()
        calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
        xyz = calc.calculate().nodeCoordinatesAsDouble
        for i in range(3):
            lo[i], hi[i] = min(lo[i], min(xyz[i::3]) * 10), max(hi[i], max(xyz[i::3]) * 10)
    return lo, hi


def save_archive(name):
    path = os.path.join(REPO, 'cad', 'fusion', 'models', name + '.f3d')
    em = design.exportManager
    em.execute(em.createFusionArchiveExportOptions(path))
    return path
