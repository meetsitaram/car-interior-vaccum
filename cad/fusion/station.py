"""Build the station in Fusion from the pure-Python model (cad/model.py).

main(stage): rebuilds one stage (model.STAGES: car, frame, arms) inside the top component 'Station'. Each stage owns
its group components ('01 Car', ...). One stage per MCP call. The document is a direct design (no timeline):
bodies are TemporaryBRepManager primitives added straight into their unit component; the posed YAMs (from
`python cad/yam.py`) come in as mesh bodies.
"""
import time

import adsk.core
import adsk.fusion

import fxlib as fx
import model as M

# look -> (library appearance to copy, colour override)
LOOKS = {
    'car paint': ('Paint - Metallic (Red)', None),
    'glass': ('Glass - Light Color', None),
    'tyre': ('Rubber - Soft', '#1c1c1c'),
    'carpet': ('Fabric (Grey)', '#2b2b2e'),
    'mat': ('Rubber - Soft', '#141414'),
    'seat': ('Fabric (Grey)', '#5a5a60'),
    'headliner': ('Fabric (White)', '#cfcabf'),
    'dash': ('Plastic - Matte (Black)', '#2a2a2a'),
    'black plastic': ('Plastic - Matte (Black)', None),
    'grey plastic': ('Plastic - Matte (Gray)', None),
    'steel blue': ('Paint - Enamel Glossy (Blue)', '#24508c'),
    'galvanized': ('Steel - Galvanized (Small)', None),
    'aluminium': ('Aluminum - Satin', None),
    'aluminium dark': ('Aluminum - Anodized Glossy (Grey)', None),
    'hose': ('Plastic - Glossy (Grey)', '#9aa0a6'),
    'yam': ('Plastic - Matte (White)', '#e6e6e6'),
    'mop blue': ('Fabric (White)', '#3b7fd9'),
    'wipe yellow': ('Fabric (White)', '#f2c230'),
    'vac red': ('Plastic - Glossy (Red)', '#d23a2a'),
}
_cache = {}


def _lib_appearance(name):
    lib = fx.app.materialLibraries.itemByName('Fusion Appearance Library')
    for n in (name, 'Plastic - Matte (Gray)'):            # itemByName raises on a missing name
        try:
            a = lib.appearances.itemByName(n)
            if a:
                return a
        except RuntimeError:
            pass


def look(key):
    if key in _cache and _cache[key].isValid:
        return _cache[key]
    name = 'cis ' + key
    try:
        a = fx.design.appearances.itemByName(name)
    except RuntimeError:
        a = None
    if a is None:
        base, col = LOOKS.get(key, ('Plastic - Matte (Gray)', None))
        a = fx.design.appearances.addByCopy(_lib_appearance(base), name)
        if col:
            h = col.lstrip('#')
            c = adsk.core.Color.create(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
            for pid in ('opaque_albedo', 'layered_diffuse', 'surface_albedo', 'transparent_color', 'metal_f0'):
                p = a.appearanceProperties.itemById(pid)
                if p and isinstance(p, adsk.core.ColorProperty):
                    try:
                        if p.connectedTexture is None:
                            p.value = c
                    except Exception:
                        pass
    _cache[key] = a
    return a


def temp_body(shape, tb):
    kind = shape[0]
    if kind == 'box':
        _, c, axes, size = shape
        obb = adsk.core.OrientedBoundingBox3D.create(fx.P(c), fx.V(axes[0]), fx.V(axes[1]),
                                                     size[0] / 10, size[1] / 10, size[2] / 10)
        return tb.createBox(obb)
    if kind == 'cyl':
        _, a, b, r0, r1 = shape
        return tb.createCylinderOrCone(fx.P(a), r0 / 10, fx.P(b), r1 / 10)
    if kind == 'sphere':
        _, c, r = shape
        return tb.createSphere(fx.P(c), r / 10)
    raise ValueError(kind)


def piece_body(p, tb):
    body = None
    for s in p.shapes:
        b = temp_body(s, tb)
        if body is None:
            body = b
        else:
            tb.booleanOperation(body, b, adsk.fusion.BooleanTypes.UnionBooleanType)
    for s in p.cuts:
        tb.booleanOperation(body, temp_body(s, tb), adsk.fusion.BooleanTypes.DifferenceBooleanType)
    return body


def build_units(parent, pieces):
    tb = adsk.fusion.TemporaryBRepManager.get()
    units, n, failed = {}, 0, []
    for p in pieces:
        units.setdefault(p.group, []).append(p)
    for gname, ps in units.items():
        stage_name, unit_name = gname.split('/', 1)
        sc = fx.child(parent, stage_name)
        comp = sc.occurrences.addNewComponent(adsk.core.Matrix3D.create()).component
        comp.name = unit_name
        for p in ps:
            if not p.shapes and not p.stl:
                continue
            try:
                if p.stl:
                    mb = comp.meshBodies.add(p.stl, adsk.fusion.MeshUnits.MillimeterMeshUnit)
                    b = mb.item(0) if hasattr(mb, 'item') else mb
                else:
                    b = comp.bRepBodies.add(piece_body(p, tb))
                b.name = p.name
                b.appearance = look(p.look)
                n += 1
            except Exception as e:
                failed.append('%s: %s' % (p.name, e))
    return n, failed


def main(stage):
    t0 = time.time()
    fx.init()
    if fx.app.activeDocument.name.split(' v')[0] != fx.DOC and not fx.app.activeDocument.name.startswith(fx.DOC):
        raise RuntimeError('active document is %r, open %r first' % (fx.app.activeDocument.name, fx.DOC))
    if fx.design.designType != adsk.fusion.DesignTypes.DirectDesignType:
        fx.design.designType = adsk.fusion.DesignTypes.DirectDesignType
    top = fx.top_occurrence().component
    m = M.Model()
    dict(M.STAGES)[stage](m)
    prefixes = sorted({p.group.split('/')[0] for p in m.pieces})
    for o in list(top.occurrences):
        if o.component.name in prefixes:
            o.deleteMe()
    n, failed = build_units(top, m.pieces)
    return dict(stage=stage, groups=prefixes, bodies=n, pieces=len(m.pieces), failed=failed,
                seconds=round(time.time() - t0, 1))


def rebuild_all():
    return [main(s) for s, _ in M.STAGES]
