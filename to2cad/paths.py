"""Where inputs and outputs live. data/ holds inputs only; every output goes to out/, in the same layout:

    data/synthetic-cad/<NN_type>/<case>/      ->  out/synthetic-cad/<NN_type>/<case>/
    data/real-cad/<part>/                     ->  out/real-cad/<part>/
    data/real-to/<study>/[<case>/]       ->  out/real-to/<study>/[<case>/]

A folder outside data/ (a copy elsewhere) gets its outputs in <folder>/results/.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'out')
SYNTHETIC_CAD = os.path.join(DATA, "synthetic-cad")       # generated parts, clean meshes from their true CAD
SYNTHETIC_TO = os.path.join(DATA, "synthetic-to")         # generated parts with topology-optimization noise
REAL_CAD = os.path.join(DATA, "real-cad")                 # real parts, meshes from CAD
REAL_TO = os.path.join(DATA, "real-to")                   # real topology-optimization case studies
PARKED = os.path.join(DATA, "parked")                     # cases set aside from the test sets (dome hybrid templates)
FIXED_MODELS = os.path.join(PARKED, "exact_models")       # exact_models' 21 fixed parts of the early tests: the TO
                                                          # classifier's and the noise studies' set, not a to2cad set
EXACT_GENERATED, EXACT_REAL, TO_CASESTUDIES = SYNTHETIC_CAD, REAL_CAD, REAL_TO    # the former names


def out_for(path):
    """The output folder for an input folder (see the module note)."""
    p = os.path.abspath(path)
    rel = os.path.relpath(p, DATA)
    if rel == '.':
        return OUT
    if not rel.startswith('..') and not os.path.isabs(rel):
        return os.path.join(OUT, rel)
    return os.path.join(p, 'results')
