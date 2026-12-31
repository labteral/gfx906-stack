#!/usr/bin/env python3
"""Check one Qwen4 serial benchmark against its separate Strata width report."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from pathlib import Path
import re
import sys
from typing import NamedTuple

from wait_intervals import COLUMNS, MS, ms, stats

TITLE = 'GPU stages per window width (ms):'
WIDTH = re.compile(r'T([1-9][0-9]?) \(n=([1-9][0-9]{0,18})\): GDN\[(.*)\] \| QSA\[(.*)\] \| total [0-9]+\.[0-9]{2} ms')
TIMES = ('waitA', 'waitB', 'waitCPU')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Row(NamedTuple):
    window: int
    layer: int
    width: int
    hits_only: int
    jobs: int
    pulls: int
    pool_ns: int
    ticks: int
    plan: int
    stage: int
    response: int

    @property
    def kind(self):
        return 'QSA' if self.layer % 4 == 3 else 'GDN'


def parse(lines):
    rows, rate, done = [], 0, False
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith('wait316'):
            continue
        require(not done, 'second session or data after footer')
        name = fields[0]
        require(all(re.fullmatch('[0-9]{1,20}', s) and int(s) < 2**64 for s in fields[1:]),
                'invalid observer field')
        if name == 'wait316_begin':
            require(not rate and len(fields) == 2 and 0 < int(fields[1]) < 2**31, 'bad header or clock')
            rate = int(fields[1])
        elif name == 'wait316_end':
            require(rows and len(fields) == 2 and len(rows) == 40 * int(fields[1]), 'window count mismatch')
            done = True
        else:
            require(rate and name == 'wait316' and len(fields) == 12, 'failed or malformed observer')
            r = Row(*map(int, fields[1:]))
            window, layer = divmod(len(rows), 40)
            require((r.window, r.layer) == (window + 1, layer), 'nonsequential window or layer')
            require(1 <= r.width <= 64 and r.hits_only in (0, 1)
                    and (not layer or r[2:4] == rows[-1][2:4]), 'mixed width or path')
            require(r.jobs + r.pulls <= min(8 * r.width, 256)
                    and (not r.hits_only or (not r.pulls and not r.stage)), 'impossible expert counts or path')
            require(0 < r.ticks <= (2**64 - 1) // 40 and r.plan + r.stage + r.response <= r.ticks,
                    'invalid stream intervals')
            rows.append(r)
    require(done, 'incomplete session')
    return rate, rows


def verify_profile(lines, rows):
    """Independently check the original profiler's rounded GDN and QSA means."""
    counts = Counter(r.width for r in rows if r.layer == 0)
    totals = Counter()
    for r in rows:
        for label, ticks in zip(TIMES, (r.plan, r.stage, r.response), strict=True):
            totals[r.width, r.kind, label] += ticks
    found = reading = False
    seen = set()
    for line in lines:
        line = line.strip()
        if line == TITLE:
            require(not found, 'multiple profiler reports')
            found = reading = True
            continue
        if not reading:
            continue
        if not re.match(r'T[0-9]', line):
            reading = False
            continue
        match = WIDTH.fullmatch(line)
        require(match, 'malformed profiler row')
        t, n = int(match[1]), int(match[2])
        require(t not in seen and n == counts[t], 'profiler width or window count mismatch')
        seen.add(t)
        for kind, body in (('GDN', match[3]), ('QSA', match[4])):
            fields = body.split()
            for label in TIMES:
                ticks = totals[t, kind, label]
                require(fields.count(label) == int(ticks > 0), 'missing or unexpected profiler field')
                if not ticks:
                    continue
                i = fields.index(label) + 1
                require(i < len(fields) and re.fullmatch(r'[0-9]{1,17}\.[0-9]{3}', fields[i]),
                        'malformed profiler duration')
                # The original profiler always assumes 40 ns/tick and prints to 0.001 ms.
                us = int(fields[i].replace('.', ''))
                require(abs(40 * ticks - us * 1000 * n) <= 500 * n, 'profiler mean mismatch')
    require(found and seen == set(counts), 'incomplete profiler width report')


def report(rate, rows, by_layer, stream):
    batches = defaultdict(list)
    for r in rows:
        key = (r.width, r.kind, r.layer if by_layer else -1, r.hits_only, r.jobs, r.pulls)
        batches[key].append(r)
    scale = Fraction(MS, rate)
    session = sum(r.ticks for r in rows) * scale
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(('clock_khz', 'width', 'kind', 'layer', 'path', 'cpu_experts', 'pcie_experts',
                  'interval', 'visits', 'layers', 'mean_pool_ms', 'mean_pool_on_ge1_ms', *COLUMNS))
    for (width, kind, layer, hits, jobs, pulls), batch in sorted(batches.items()):
        key = (rate, width, kind, 'all' if layer == -1 else layer, 'hits' if hits else 'host', jobs, pulls)
        sampled = sum(r.ticks for r in batch) * scale
        pool = ms(sum(r.pool_ns for r in batch) / len(batch))
        for name in (('response',) if hits else ('plan', 'stage', 'response')):
            times = [getattr(r, name) * scale for r in batch]
            slow = [r.pool_ns for r, t in zip(batch, times, strict=True) if t >= MS]
            out.writerow((*key, name, len(batch), len({r.layer for r in batch}), pool,
                          ms(sum(slow) / len(slow)) if slow else '', *stats(times, sampled, session)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log', required=True, type=Path, help='observer stderr')
    ap.add_argument('--profile', required=True, type=Path, help='same run, Strata stdout with per-width report')
    ap.add_argument('--by-layer', action='store_true')
    args = ap.parse_args()
    with args.log.open(errors='replace') as stream:
        rate, rows = parse(stream)
    with args.profile.open(errors='replace') as stream:
        verify_profile(stream, rows)
    report(rate, rows, args.by_layer, sys.stdout)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'FAIL  {exc}')
