"""The generated set (data/synthetic-cad and its results in out/synthetic-cad) reorganized into one folder per set,
numbered as gen_random.SETS (01_extrude ... 21_hyb_flange_hub); a set holds the cases of its generators
(gen_random.MERGED: chamfered_003 goes to 12_extrude_fillet), gen_random.SIZE cases of each (seeds 0-49, or fewer).
Cases past the size go to data/parked/surplus/ and out/parked/surplus/ (their old folder names), and their rows
leave out/synthetic-cad/to2cad_results.jsonl; the other rows get their new case paths. Cases of a generator not in
the set (mass, heightfield, shell) and parked seeds (gen_random.PARKED_SEEDS: curved_022, helical) go to
data/parked/GEN/ and out/parked/GEN/. Rows of cases with no case folder (a parked set's old rows: 07_rodframe) leave
the results. Missing seeds are listed with the command that makes them. Run again after a change of the sets.

Usage (from the repository root, with no run going):
    python -m to2cad.testbed.reorganize_sets            the plan only
    python -m to2cad.testbed.reorganize_sets --apply    move the folders and rewrite the results
"""
import argparse
import json
import os
import re
import shutil
from collections import defaultdict

from to2cad.paths import DATA, SYNTHETIC_CAD
from to2cad.testbed.gen_fillets import NO_BUILD
from to2cad.testbed.gen_random import ABC_LIKE, GENERATORS, GENS, PARKED_SEEDS, SIZE, set_folder

ROOT = os.path.dirname(DATA)
OUT_SET = os.path.join(ROOT, 'out', 'synthetic-cad')
PARKED = {SYNTHETIC_CAD: os.path.join(DATA, 'parked'), OUT_SET: os.path.join(ROOT, 'out', 'parked')}
MAKE = {'gen_random': [g for g in GENERATORS if g in [n for n, _, _, _ in GENS]],
        'gen_fillets': [g for g in GENERATORS if g.endswith('_fillet')],
        'gen_hybrid': [g for g in GENERATORS if g.startswith('hyb_')],
        'gen_abclike': [g for g in GENERATORS if g in ABC_LIKE]}


def cases():
    """(old relative path, generator, seed) of every case folder of the data set."""
    out = []
    for top in sorted(os.listdir(SYNTHETIC_CAD)):
        d = os.path.join(SYNTHETIC_CAD, top)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            tj = os.path.join(d, name, 'truth.json')
            if not os.path.exists(tj):
                continue
            t = json.load(open(tj))
            m = re.search(r'_(\d+)$', name)
            seed = t.get('seed', int(m.group(1)) if m else None)
            out.append((top + '/' + name, t.get('generator'), seed))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='move the folders and rewrite the results (else the plan only)')
    a = ap.parse_args()
    plan, kept, extra, other = {}, defaultdict(set), defaultdict(int), defaultdict(int)
    for rel, gen, seed in cases():                 # rel -> (new path, kept in the set)
        name = rel.split('/')[1]
        if gen in GENERATORS and seed is not None and seed < SIZE[gen] and seed not in PARKED_SEEDS.get(gen, ()):
            plan[rel] = (set_folder(gen) + '/' + name, True)
            kept[gen].add(seed)
        elif gen in GENERATORS and seed not in PARKED_SEEDS.get(gen, ()):   # past the size: parked/surplus/OLD/
            plan[rel] = ('surplus/' + rel, False)
            extra[gen] += 1
        else:                                      # not in the set (mass, heightfield; a parked seed): parked/GEN/
            plan[rel] = ((gen or rel.split('/')[0]) + '/' + name, False)
            other[gen] += 1
    print('%-4s %-24s %-22s %5s %6s  %s' % ('', 'folder', 'generator', 'kept', 'parked', 'missing seeds'))
    missing = {}
    for gen in GENERATORS:
        skip = set(PARKED_SEEDS.get(gen, ())) | set(NO_BUILD.get(gen, ()))
        miss = sorted(set(range(SIZE[gen])) - kept[gen] - skip)
        missing[gen] = miss
        print('%-4s %-24s %-22s %5d %6d  %s' % ('', set_folder(gen), gen, len(kept[gen]), extra[gen],
                                                ', '.join(map(str, miss)) if miss else '-'))
    for gen, n in other.items():
        print('     %s: %d case(s) of a generator not in the set, to parked/%s' % (gen, n, gen))
    moves = sum(1 for rel, (new, keep) in plan.items() if not keep or new != rel)
    print('%d case folder(s) to move (data and out)' % moves)
    res = os.path.join(OUT_SET, 'to2cad_results.jsonl')
    if os.path.exists(res):
        rs = [json.loads(line)['case'] for line in open(res) if line.strip()]
        gone = [c for c in rs if c not in plan or not plan[c][1]]
        print('results: %d row(s), %d to leave (%s)' % (len(rs), len(gone),
              ', '.join(sorted({c.split('/')[0] for c in gone})) or '-'))
    if not a.apply:
        print('the plan only: run again with --apply to move them')
        return
    for root in (SYNTHETIC_CAD, OUT_SET):
        for rel, (new, keep) in plan.items():
            src = os.path.join(root, *rel.split('/'))
            dst = os.path.join(root if keep else PARKED[root], *new.split('/'))
            if not os.path.isdir(src) or os.path.abspath(src) == os.path.abspath(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                raise SystemExit('%s exists; nothing more moved' % dst)
            shutil.move(src, dst)
        for top in os.listdir(root):             # the old folders left empty
            d = os.path.join(root, top)
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
    if os.path.exists(res):
        rows, dropped = [], 0
        for line in open(res):
            if not line.strip():
                continue
            r = json.loads(line)
            new, keep = plan.get(r['case'], (r['case'], False))   # no case folder: the row leaves
            if not keep:
                dropped += 1
                continue
            r['case'] = new
            rows.append(json.dumps(r) + '\n')
        open(res, 'w').writelines(rows)
        print('%s: %d row(s) kept with their new paths, %d dropped' % (res, len(rows), dropped))
    for prog, gens in MAKE.items():
        need = [g for g in gens if missing[g]]
        if need:
            names = ' '.join(g[4:] if g.startswith('hyb_') else g for g in need)
            print('to make the missing seeds: python -m to2cad.testbed.%s --only %s' % (prog, names))


if __name__ == '__main__':
    main()
