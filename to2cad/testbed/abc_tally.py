"""Tally of a run_abc results file, in blocks of N models in the order they finished.

Each line: models done, the block's counts (built, of them accepted with error below 1e-4; rejected;
approximate; failed; mismatch), and the running totals. With --watch the file is read again every
--every seconds and a line is printed each time another block of N is complete.

Usage (from the repository root):
    python -m to2cad.testbed.abc_tally D:\\abc\\out_b1130 [--block 50] [--watch] [--every 60] [--total 1576]
"""
import argparse, json, os, time
from collections import Counter

KEYS = ('built', 'rejected', 'approximate', 'failed', 'mismatch')


def rows(od):
    p = os.path.join(od, 'abc_results.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def counts(R):
    from to2cad.testbed.run_to2cad import error
    c = Counter(r['result'] for r in R)
    c['exact'] = sum(1 for r in R if r['result'] == 'built' and (error(r) or 0) < 1e-4)
    c['iou99'] = sum(1 for r in R if r['result'] != 'mismatch' and isinstance(r.get('iou'), (int, float))
                     and r['iou'] >= 0.99)
    return c


def line(n, blk, tot, total):
    def fmt(c):
        ok = sum(c[k] for k in KEYS) - c['mismatch']
        return ('built %3d (<1e-4 %3d) rej %3d apx %3d fail %3d mism %3d  built %5.1f %%  IoU>=0.99 %5.1f %%'
                % (c['built'], c['exact'], c['rejected'], c['approximate'], c['failed'], c['mismatch'],
                   100 * c['built'] / ok if ok else 0, 100 * c['iou99'] / ok if ok else 0))
    head = '%5d%s' % (n, '/%d' % total if total else '')
    return '%s | %s' % (head, fmt(tot))            # the running totals only (blk: kept in the signature)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--block', type=int, default=50)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--every', type=int, default=60)
    ap.add_argument('--total', type=int, default=0)
    a = ap.parse_args()
    shown = 0
    while True:
        R = rows(a.out)
        while shown + a.block <= len(R):
            shown += a.block
            print(line(shown, counts(R[shown - a.block:shown]), counts(R[:shown]), a.total), flush=True)
        if not a.watch:
            if shown < len(R):
                print(line(len(R), counts(R[shown:]), counts(R), a.total) + '  (partial block)')
            return
        if a.total and len(R) >= a.total:
            if shown < len(R):
                print(line(len(R), counts(R[shown:]), counts(R), a.total) + '  (last block)')
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
