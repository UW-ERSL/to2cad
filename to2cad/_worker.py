"""Child-process entry for OCC operations that can crash or exhaust memory.

    python -m to2cad._worker split <in.brep> <out.brep> <fuzzy> <nondestructive>
    python -m to2cad._worker clean <in.brep> <out.brep> <mem_bytes>
"""

import sys


def _watchdog(mem):
    """Exit (code 3) when this process's resident memory passes mem bytes; for systems without RLIMIT_AS."""
    import os
    import threading
    import time
    try:
        import psutil
    except ImportError:
        return
    proc = psutil.Process()

    def watch():
        while True:
            if proc.memory_info().rss > mem:
                os._exit(3)
            time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()


def main():
    op, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    import cadquery as cq
    if op == "split":
        from to2cad.exact.brep_helpers import _split
        fuzzy, nd = float(sys.argv[4]), sys.argv[5] == "1"
        parts = list(cq.Shape.importBrep(src))
        cells = _split(parts[0], [t.wrapped for t in parts[1:]], fuzzy, nd)
        if cells:
            cq.Compound.makeCompound(cells).exportBrep(dst)
    elif op == "clean":
        mem = int(sys.argv[4])
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except Exception:                        # no resource module (Windows): a watchdog thread instead
            _watchdog(mem)
        from cadquery import func as cf
        cf.clean(cq.Shape.importBrep(src)).exportBrep(dst)


if __name__ == "__main__":
    main()
