#!/usr/bin/env python3
"""Read one complete 15-way Maya IQ worker observation. No individual thread IDs."""
import argparse
import csv
from pathlib import Path
import re
import sys
from typing import NamedTuple

from wait_intervals import ms, pct


class Summary(NamedTuple):
    spin_us: int
    batches: int
    tickets: int
    worker_visits: int
    caller_visits: int
    elapsed: int
    wall: int
    used: int
    near: int


class Counts(NamedTuple):
    cutoff_us: int
    slow: int
    service: int
    last: int
    tail: int
    exposed: int
    absent: int
    peers: int
    peer_absent: int
    matched: int
    pairs: int
    repeats: int
    background: int


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(lines):
    order = ('workers317_begin', 'workers317', 'workers317', 'workers317', 'workers317_end')
    records = []
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith('workers317'):
            continue
        i = len(records)
        require(i < len(order) and fields[0] == order[i], 'failed, mixed or unordered capture')
        require(len(fields) == (10, 14, 14, 14, 2)[i] and
                all(re.fullmatch('[0-9]{1,20}', v) and int(v) < 2**64 for v in fields[1:]),
                'invalid worker field')
        records.append(tuple(map(int, fields[1:])))
    require(len(records) == 5, 'incomplete worker capture')
    s = Summary(*records[0])
    visits = s.worker_visits + s.caller_visits
    require(s.spin_us <= 1000000 and s.near < s.batches == records[-1][0] and s.elapsed > 0 and
            s.worker_visits <= 14 * s.batches and s.caller_visits <= s.batches <= visits <= s.tickets and
            s.wall <= 14 * s.elapsed, 'invalid batch totals')
    rows = [Counts(*v) for v in records[1:4]]
    for cutoff, r in zip((250, 1000, 4000), rows, strict=True):
        require(r.cutoff_us == cutoff and r.slow <= s.worker_visits and r.service <= s.caller_visits
                and r.slow * cutoff * 1000 <= s.wall and r.last <= min(s.batches, r.slow)
                and r.tail <= s.elapsed and bool(r.tail) == bool(r.last), 'invalid delay totals')
        d, p = r.exposed - r.absent, r.peers - r.peer_absent
        require(r.exposed <= r.slow and r.peers <= s.worker_visits - r.slow
                and r.exposed + r.peers <= 14 * s.near and r.matched <= min(s.near, d, p)
                and r.matched <= r.pairs <= min(49 * r.matched, d * p, 13 * min(d, p))
                and max(r.repeats, r.background) <= r.pairs, 'invalid paired counts')
    for a, b in zip(rows, rows[1:]):
        require(a.exposed + a.peers == b.exposed + b.peers and
                a.absent + a.peer_absent == b.absent + b.peer_absent and
                all(getattr(a, k) >= getattr(b, k) for k in ('slow', 'service', 'last', 'tail', 'exposed', 'absent')),
                'inconsistent nested cutoffs')
    return s, rows


def report(s, rows, task, stream):
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(('task', *Summary._fields[:5], 'batch_ms', 'worker_wall_ms', 'worker_cpu_ms', 'near',
                  *Counts._fields[:4], 'margin_ms', *Counts._fields[5:],
                  'repeat_pct', 'peer_pct', 'absent_pct', 'peer_absent_pct'))
    for r in rows:
        out.writerow((task, *s[:5], ms(s.elapsed), ms(s.wall), ms(s.used), s.near,
                      *r[:4], ms(r.tail), *r[5:], pct(r.repeats, r.pairs), pct(r.background, r.pairs),
                      pct(r.absent, r.exposed), pct(r.peer_absent, r.peers)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', choices=('A1', 'B1'), required=True)
    ap.add_argument('--log', type=Path, required=True)
    args = ap.parse_args()
    try:
        with args.log.open(errors='replace') as stream:
            summary, counts = parse(stream)
        report(summary, counts, args.task, sys.stdout)
    except (ValueError, OSError) as exc:
        sys.exit(f'FAIL  {exc}')
