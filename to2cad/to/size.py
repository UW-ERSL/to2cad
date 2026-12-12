"""Size scale of a TO run: every length a TO module decides with is a fraction of the part's size.

The TO modules were tuned on parts given in mm; their length constants stay written in those mm and each module
records REF, the bounding-box diagonal (mm) of the part they were set on. For a part of diagonal L (model units),
set_size(L) multiplies each registered constant by s = L / REF, so a decision depends only on the geometry relative
to the bounding box, never on the units: a part scaled by any factor gives the same decisions, and on the part of
diagonal REF the constants have their tuned values. Each module also gets SC = s for lengths written inline.

  register(globals(), REF, names, tables)   at the end of a module's constants: names are module-level lengths
      (numbers, tuples or dicts of numbers); tables maps a name to the keys of its per-level dicts that are lengths
      (DETAIL = {1: dict(tol=2.0, ...), ...}: tables={'DETAIL': ('tol',)})
  set_size(L)                               before a run (inputs.load calls it)
"""
import copy

# the parts the constants were set on: bounding-box diagonals in mm
REF_CANTILEVER = 16400 ** 0.5          # 120 x 40 x 20 mm: 128.06 mm (plates, height fields, planar trusses)
REF_KNUCKLE = 24625 ** 0.5             # 90 x 125 x 30 mm: 156.92 mm (3D frames, hubs on any axis)
REF_CRANKARM = 40.88 ** 0.5 * 25.4     # 6.2 x 1.2 x 1.0 in: 162.40 mm (hubs and web, swept members, slot bars)

_registry = []
L = None                       # diagonal of the current part (model units), None before set_size


def _scale(v, s):
    if isinstance(v, dict):
        return {k: _scale(x, s) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return type(v)(_scale(x, s) for x in v)
    return v * s


def register(g, ref, names=(), tables=None, scale='SC'):
    """scale: the module global that receives s (SC)."""
    tables = tables or {}
    base = {n: copy.deepcopy(g[n]) for n in list(names) + list(tables)}
    g.setdefault(scale, 1.0)
    _registry.append((g, float(ref), tuple(names), dict(tables), base, scale))
    if L is not None:
        _apply(_registry[-1])


def _apply(entry):
    g, ref, names, tables, base, scale = entry
    s = round(L / ref, 9)                # float noise of the part's box (90.0000000012) left out: 1 on the reference
    g[scale] = s
    for n in names:
        g[n] = _scale(base[n], s)
    for n, keys in tables.items():
        t = copy.deepcopy(base[n])
        for lvl in ([t] if not any(isinstance(v, dict) for v in t.values()) else t.values()):   # a table or one dict
            for k in keys:
                if k in lvl and lvl[k] is not None:
                    lvl[k] = lvl[k] * s
        g[n] = t


def set_size(diagonal):
    """Scale every registered module's lengths to a part of this bounding-box diagonal (model units)."""
    global L
    L = float(diagonal)
    for e in _registry:
        _apply(e)


def p10(ref):
    """Power of ten nearest to s = L / ref (1 for parts within a factor 3.16 of the reference): grids of round
    values (radii, joint coordinates) scale by it, so rounded values stay round numbers."""
    import math
    return 1.0 if L is None else 10.0 ** round(math.log10(L / ref))


def factor(ref):
    """s for a module that does not register (1 before set_size)."""
    return 1.0 if L is None else round(L / ref, 9)
