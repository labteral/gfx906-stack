#!/usr/bin/env python3
"""Measure long fetch and response intervals in one serial Maya capture.

Without arguments, reproduce the table from both published 114 sessions.
Use --log and --task for one complete sample150g capture. Add --clocks for
the ticks226 overlay. The two poll rows are contained in fetch.
"""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from pathlib import Path
import sys
from typing import NamedTuple

from maya_sample150 import STAGES, parse, require
from maya_stages import DATA, STAGES as OLD, samples

MS = 1_000_000  # nanoseconds per ms
TASKS = ('A1', 'B1')
BUCKETS = ('0', '1-3', '4-6', '7+', 'unknown')
COLUMNS = ('session', 'width', 'layer', 'cpu_experts', 'pulls', 'scheduled_bytes', 'interval',
           'visits', 'layers', 'sampled_ms', 'interval_ms', 'interval_pct',
           'p50_ms', 'p95_ms', 'p99_ms', 'max_ms')
TAIL = ('count', 'ms', 'interval_pct', 'sampled_pct', 'session_pct')


class Visit(NamedTuple):
    layer: int
    width: int
    bucket: int
    pulls: int | None
    payload: int | None
    sampled: int
    intervals: dict


def archived(task):
    path = DATA / f'maya-stages-114-{task.lower()}-solo.csv'
    rows = []
    for _, layer, width, times in samples(path):
        ns = [round(t * MS) for t in times]
        rows.append(Visit(layer, width, 4, None, None, sum(ns),
                          dict(fetch=ns[OLD.index('transfer')], wait=ns[OLD.index('wait')])))
    require({r.layer for r in rows} == set(range(40)), 'incomplete archived layer coverage')
    return rows


def observed(lines, clocks=False):
    if clocks:
        from maya_ticks226 import parse as read_clocks
        pairs = ((t.row, t) for t in read_clocks(lines))
    else:
        def plain():
            for line in lines:
                require(not line.lstrip().startswith('ticks226'), 'use --clocks for ticks226')
                yield line
        pairs = ((r, None) for r in parse(plain()))
    rows = []
    for r, ticks in pairs:
        require(r.groups is not None, 'distinct CPU counts require sample150g')
        bucket = 0 if r.groups == 0 else 1 if r.groups <= 3 else 2 if r.groups <= 6 else 3
        ns = [round(t * MS) for t in r.ms]
        intervals = dict(fetch=ns[STAGES.index('fetch')], wait=ns[STAGES.index('wait')])
        if ticks:
            # Exact comparisons at the cutoffs, including non-integral ns per tick.
            intervals['publish_poll'] = Fraction(ticks.publication * MS, ticks.khz)
            intervals['ready_poll'] = Fraction(ticks.readiness * MS, ticks.khz)
        rows.append(Visit(r.layer, r.width, bucket, r.pulls, r.payload, sum(ns), intervals))
    return rows


def pct(part, whole):
    return f'{float(100 * part / whole):.6f}' if whole else ''


def ms(value):
    return f'{float(value / MS):.6f}'


def stats(times, sampled, session):
    ordered = sorted(times)
    elapsed = sum(ordered)
    yield from (ms(sampled), ms(elapsed), pct(elapsed, sampled))
    for p in (50, 95, 99, 100):
        yield ms(ordered[(p * len(ordered) - 1) // 100])
    for cutoff in (1, 4):
        tail = [v for v in ordered if v >= cutoff * MS]
        duration = sum(tail)
        yield from (len(tail), ms(duration), pct(duration, elapsed),
                    pct(duration, sampled), pct(duration, session))


def report(sessions, by_layer, stream):
    out = csv.writer(stream, lineterminator='\n')
    out.writerow((*COLUMNS, *(f'ge{cutoff}_{name}' for cutoff in (1, 4) for name in TAIL)))
    for label, rows in sessions:
        session = sum(r.sampled for r in rows)
        require(session > 0, 'empty session')
        groups = defaultdict(list)
        for r in rows:
            layer = r.layer if by_layer else -1
            if r.pulls is None and not by_layer:
                # The archive has no assignment counters. Add an all-width overview.
                widths = (0, r.width)
            else:
                widths = (r.width,)
            for width in widths:
                groups[width, layer, r.bucket, r.pulls, r.payload].append(r)
        for (width, layer, bucket, pulls, payload), batch in sorted(groups.items()):
            key = (label, width or 'all', 'all' if layer == -1 else layer, BUCKETS[bucket],
                   'unknown' if pulls is None else pulls, 'unknown' if payload is None else payload)
            sampled = sum(r.sampled for r in batch)
            layers = len({r.layer for r in batch})
            for name in batch[0].intervals:
                times = [r.intervals[name] for r in batch]
                out.writerow((*key, name, len(batch), layers, *stats(times, sampled, session)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log', type=Path)
    ap.add_argument('--task', choices=TASKS)
    ap.add_argument('--by-layer', action='store_true', help='keep each layer and exact width separate')
    ap.add_argument('--clocks', action='store_true', help='require complete ticks226 records')
    args = ap.parse_args()
    if bool(args.log) != bool(args.task) or (args.clocks and not args.log):
        ap.error('use --task and --log together, with optional --clocks')
    if args.log:
        with args.log.open() as stream:
            rows = observed(stream, args.clocks)
        sessions = [(f'{args.task}-{"226" if args.clocks else "150"}', rows)]
    else:
        sessions = [(f'{task}-114', archived(task)) for task in TASKS]
    report(sessions, args.by_layer, sys.stdout)


if __name__ == '__main__':
    main()
