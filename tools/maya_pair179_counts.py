#!/usr/bin/env python3
"""Count ready groups that meet the pairing shape in the held rank131 replay."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import sys

sys.dont_write_bytecode = True
import maya_ready169 as ready
from maya_cache_replay import require

DATA = ready.TABLE.with_name('maya-pair179.csv')
FIELDS = ('width', 'down', 'visits', 'seven_plus', 'singleton_seven', 'experts', 'original', 'removed')


def replay(trace):
    cells = defaultdict(Counter)

    def visit(width, down, sizes):
        row = cells[width, down]
        n = len(sizes)
        require(not sizes or max(sizes) <= 8, 'split group would change the entry count')
        row['visits'] += 1
        row['original'] += 117*n
        row['seven_plus'] += n >= 7
        if n >= 7 and max(sizes) == 1:
            row['singleton_seven'] += 1
            row['experts'] += n
            row['removed'] += 40*(n-1)

    base = ready.replay(trace,visit)
    require(base == ready.read(), 'different rank131 schedule')
    return [dict(width=w, down=fmt, **{k:r[k] for k in FIELDS[2:]}) for (w,fmt),r in sorted(cells.items())]


def read():
    with DATA.open() as stream:
        return [{k: v if k == 'down' else int(v) for k,v in r.items()} for r in csv.DictReader(stream)]


def check(rows):
    base = ready.read()
    ready.check(base)
    totals = Counter()
    require(len(rows) == len(base), 'incomplete histogram')
    for r,b in zip(rows,base):
        require(tuple(r) == FIELDS and all(type(v) is int and v >= 0 for k,v in r.items() if k != 'down'),
                'invalid row')
        require((r['width'],r['down'],r['visits'],r['seven_plus'],r['original']) ==
                (b['width'],b['down'],b['layer_windows'],b['seven_plus'],117*b['entries']), 'batch drift')
        n,e = r['singleton_seven'],r['experts']
        mixed = b['eligible_batches']-b['all_singleton_batches']
        require(max(0,r['seven_plus']-mixed) <= n <= min(r['seven_plus'], b['all_singleton_batches']),
                'bad intersection')
        require(7*n <= e <= min(6*r['width']*n,b['entries']) and r['removed'] == 40*(e-n), 'invalid tickets')
        totals.update({k:r[k] for k in FIELDS[2:]})
    return totals


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--trace',type=Path)
    ap.add_argument('--emit',action='store_true')
    opt = ap.parse_args()
    require(not opt.emit or opt.trace, '--emit requires --trace')
    rows = replay(opt.trace.read_bytes()) if opt.trace else read()
    totals = check(rows)
    if opt.emit:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:
        require(rows == read(), 'unexpected pairing counts')
    print('PASS ', dict(totals), file=sys.stderr)
