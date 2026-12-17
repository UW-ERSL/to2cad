"""Two changes to CADFit's source: python patch_cadfit.py CADFIT_FOLDER (safe to run again).

CADFit writes '{path}' into the CadQuery programs it runs; a Windows path there holds backslashes (\\U, \\b, ...)
that Python reads as escapes. The path is written with forward slashes instead.
extract_planar_contours.py starts 30 workers whatever CADFIT_INNER_WORKERS says (6.5 GB for one model of 544
triangles); it now takes its number of workers from CADFIT_INNER_WORKERS, as the later steps do.
The algorithm is not changed.
"""
import os
import re
import sys

NAMES = ("output_stl_path", "stl_output")
FILES = ("cadquery_ops.py", "refine_edges.py", "run_pipeline.py")


def main():
    if sys.argv[1] == "--check-python":                       # setup_cadfit.py: is this the environment's own Python
        sys.exit(os.path.basename(sys.prefix) != "cadfit" or sys.version_info[:2] != (3, 10))
    total = 0
    p = os.path.join(sys.argv[1], "extract_planar_contours.py")
    src = open(p, encoding="utf-8", newline="").read()
    old = "'--num-workers', type=int, default=30,"
    new = "'--num-workers', type=int, default=int(os.environ.get('CADFIT_INNER_WORKERS', 30)),"
    if old in src:
        open(p, "w", encoding="utf-8", newline="").write(src.replace(old, new))
        total += 1
    elif new not in src:
        sys.exit("extract_planar_contours.py: --num-workers not found (another version of CADFit?)")
    for f in FILES:
        p = os.path.join(sys.argv[1], f)
        src = open(p, encoding="utf-8", newline="").read()
        out = []
        for line in src.splitlines(keepends=True):
            if re.search(r"(append|f?writelines)\(f\"", line):
                for n in NAMES:
                    new = line.replace("{%s}" % n, "{%s.replace(chr(92), '/')}" % n)
                    if new != line:
                        line = new.replace('f"', 'f"""', 1)
                        line = re.sub(r'"\)(\r?\n)$', r'""")\1', line)
                        total += 1
            out.append(line)
        new = "".join(out)
        compile(new, p, "exec")
        if new != src:
            open(p, "w", encoding="utf-8", newline="").write(new)
    print("patched lines:", total)


if __name__ == "__main__":
    main()
