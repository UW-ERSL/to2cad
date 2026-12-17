"""Run in CADFit's environment: python export_step.py PROGRAM.py INPUT.stl OUT.step

Runs a CadQuery program written by CADFit, takes its final solid, undoes CADFit's normalization (centre of the STL's
box to the origin, largest extent to 2: exact, nothing is fitted) and writes a STEP file in mm (ABC STL: metres).
The last line printed is a JSON record: volume, number of solids, whether the solids could be fused.

The final solid is `final_result` when the program defines it (after a cut or union pass), else `result`. CADFit
removes every print line from its final program, which leaves `except` clauses without a body where fillets or
chamfers were applied (a SyntaxError); such a clause gets `pass`. CADFit finds its fillets on the union of its solids,
but the program it writes takes the first solid only (`result.val()`) and loses the others; here the program takes
their union, fused in CADFit's order (refine_edges._coalesce_workplane), so that its edge numbers hold and the solid
scored is the one CADFit optimized.
"""
import json
import re
import sys


def repaired(src):
    out, lines, n = [], src.splitlines(), 0
    for i, line in enumerate(lines):
        out.append(line)
        m = re.match(r"(\s*)except\b.*:\s*$", line)
        if m:
            nxt = next((x for x in lines[i + 1:] if x.strip()), "")
            if len(nxt) - len(nxt.lstrip()) <= len(m.group(1)):
                out.append(m.group(1) + "    pass")
                n += 1
    return "\n".join(out) + "\n", n


def coalesced(wp):
    """The union of the solids on a Workplane's stack, as CADFit's refine_edges._coalesce_workplane."""
    import cadquery as cq
    solids = [s for v in wp.vals() for s in v.Solids()]
    out = solids[0]
    for s in solids[1:]:
        out = out.fuse(s)
    return cq.Solid(out.wrapped)


def main():
    import cadquery as cq
    import trimesh
    program, stl, step = sys.argv[1:4]
    src, fixed = repaired(open(program, encoding="utf-8").read())
    src = "\n".join(x for x in src.splitlines() if "exporters.export(" not in x and ".exportStl(" not in x)
    src, refined = re.subn(r"^(\w+) = _CQSolid\(\1\.val\(\)\.wrapped\)$", r"\1 = _coalesced(\1)", src, flags=re.M)
    env = {"__name__": "cadfit_program", "_coalesced": coalesced}
    exec(compile(src, program, "exec"), env)
    r = env["final_result"] if "final_result" in env else env["result"]
    vals = r.vals() if isinstance(r, cq.Workplane) else [r]
    solids = [s for v in vals if isinstance(v, cq.Shape) for s in v.Solids()]
    if not solids:
        sys.exit("no solid")
    total = sum(abs(s.Volume()) for s in solids)
    largest = max(abs(s.Volume()) for s in solids)
    shape, fused = solids[0], True
    if len(solids) > 1:                       # CADFit adds solids that may overlap; its STL is their union
        try:
            f = solids[0].fuse(*solids[1:]).clean()
            fused = bool(f.isValid()) and largest * (1 - 1e-6) <= abs(f.Volume()) <= total * (1 + 1e-6)
        except Exception:
            fused = False
        shape = f if fused else cq.Compound.makeCompound(solids)
    m = trimesh.load(stl, force="mesh")
    lo, hi = m.bounds
    c, k = 0.5 * (lo + hi), 1000.0 * float((hi - lo).max()) / 2.0
    shape = shape.scale(k).translate(cq.Vector(*(1000.0 * c)))
    cq.exporters.export(cq.Workplane().add(shape), step)
    print(json.dumps(dict(solids=len(solids), fused=fused, valid=bool(shape.isValid()),
                          program_volume=abs(shape.Volume()), repaired_lines=fixed,
                          refined=bool(refined))))


if __name__ == "__main__":
    main()
