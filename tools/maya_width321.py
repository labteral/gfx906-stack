#!/usr/bin/env python3
"""Compare grouped verification widths within a request and layer in archive 114."""
from collections import defaultdict
import csv
from fractions import Fraction
import sys

from maya_stages import DATA, STAGES, samples

FIELDS = ('session', 'wide', 'requests', 'layers', 'pairs', 'all_2', 'all_wide', 'matched_2', 'matched_wide',
          'longer_fetch', 'longer_wait', 'longer_total', 'fetch_2_us', 'fetch_wide_us',
          'wait_2_us', 'wait_wide_us', 'total_2_us', 'total_wide_us', 'per_position_2_us',
          'per_position_wide_us', 'request_weighted_fetch_delta_us', 'request_weighted_wait_delta_us')


def paired(visits, wide):
    if not 3 <= wide <= 6:
        raise ValueError('use a grouped width from three through six')
    groups = {w: defaultdict(list) for w in (2, wide)}
    for request, turn, layer, width, times in visits:
        if width not in groups:
            continue
        ns = [round(t*1_000_000) for t in times]
        groups[width][request, turn, layer].append(
            (ns[STAGES.index('transfer')], ns[STAGES.index('wait')], sum(ns)))
    keys = sorted(groups[2].keys() & groups[wide].keys())
    if not keys:
        raise ValueError('no request and layer observed at both widths')

    # Average repeats before pairing. Each matched key gets one vote.
    def means(rows):
        return tuple(sum(values, Fraction(0)) / len(rows) for values in zip(*rows))

    sides = [[means(rows[key]) for key in keys] for rows in groups.values()]
    deltas = [tuple(y-x for x, y in zip(a, b)) for a, b in zip(*sides)]
    by_request = defaultdict(list)
    for key, delta in zip(keys, deltas):
        by_request[key[0]].append(delta)
    per_request = means([means(rows) for rows in by_request.values()])
    a, b = map(means, sides)
    return (len(by_request), len({key[2] for key in keys}), len(keys),
            *(sum(map(len, rows.values())) for rows in groups.values()),
            *(sum(len(rows[key]) for key in keys) for rows in groups.values()),
            *(sum(d > 0 for d in column) for column in zip(*deltas)),
            a[0], b[0], a[1], b[1], a[2], b[2], a[2]/2, b[2]/wide, *per_request[:2])


def table():
    for task in ('A1', 'B1'):
        path = DATA / f'maya-stages-114-{task.lower()}-solo.csv'
        visits = list(samples(path, include_request=True))
        for wide in range(3, 7):
            fields = paired(visits, wide)
            yield (task + '-114', wide, *fields[:10], *(f'{float(ns / 1000):.3f}' for ns in fields[10:]))


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(FIELDS)
    writer.writerows(table())
