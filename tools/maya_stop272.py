#!/usr/bin/env python3
"""Weight static loop path ranges by public group frequencies. No hardware rates."""
import csv
import sys

sys.dont_write_bytecode = True
import maya_pick271 as pick
from maya_anchor135 import require

ARMS = ('block', 'pick271', 'stop272')
COUNTS = ('instructions', 'waits', 'branches')


def load():
    with pick.PATHS.open() as f:
        rows = list(csv.DictReader(f))
    return [{k: v if k in ('arm', 'format') else int(v) for k, v in r.items()} for r in rows]


def check(rows):
    expected = [(arm, fmt, n, live) for arm in ARMS for fmt, n in pick.EARLY.values() for live in range(1, n+1)]
    require(len(rows) == len(expected), 'path coverage')
    base = pick.load()
    early = pick.load('stop272')
    require([r for r in base if r['arm'] == 'block' and (r['format'], int(r['capacity'])) in pick.EARLY.values()]
            == early[:len(pick.EARLY)], 'different controls')
    kernels = {(r['arm'], r['format'], int(r['capacity'])): r for r in base + early}
    for r, (arm, fmt, n, live) in zip(rows, expected, strict=True):
        require((r['arm'], r['format'], r['capacity'], r['live']) == (arm, fmt, n, live), 'path order')
        kernel = kernels[arm, fmt, n]
        require(r['signatures'] >= 1 and r['dots'] == live*8 and r['fmac'] == live, 'path arithmetic')
        require(r['vector_loads'] == 3+3*live and r['lds_reads'] == 4+live-int(arm == 'stop272'), 'path reads')
        for key in COUNTS:
            lo, hi = r[key+'_min'], r[key+'_max']
            bound = int(kernel['branches' if key == 'branches' else 'loop_'+key])
            require(0 < lo <= hi <= bound, 'path outside loop')
            if r['signatures'] == 1:
                require(lo == hi, 'inconsistent single cost')
            if arm == 'stop272' and live == n:
                require(lo == bound, 'full path does not cover loop')
        if arm == 'stop272':
            require(r['signatures'] == 1 and r['branches_max'] == live+1, 'inactive tests remain')


def weighted(rows):
    check(rows)
    groups = {(r['format'], r['capacity']): r for r in pick.workload()}
    yield from summarize(rows, ARMS, groups)


def summarize(rows, arms, groups):
    for arm in arms:
        subset = [r for r in rows if r['arm'] == arm]
        # Include every active count. The one-live view is a subset of all.
        for scope in ('one', 'all'):
            pairs = [(r, groups[r['format'], r['capacity']]['live_'+str(r['live'])])
                     for r in subset if scope == 'all' or r['live'] == 1]
            total = sum(weight for _, weight in pairs)
            require(total > 0, 'empty group mix')
            row = dict(arm=arm, scope=scope, groups=total, picks=sum(r['live']*w for r, w in pairs))
            for key in COUNTS:
                for suffix in ('_min', '_max'):
                    field = key+suffix
                    row[field] = f'{sum(r[field]*w for r, w in pairs)/total:.3f}'
            yield row


if __name__ == '__main__':
    sys.stdout.write(pick.to_csv(list(weighted(load()))))
