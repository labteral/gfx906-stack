"""Offline next-use diagnostic. Run with a private route71 trace or check public totals.

Each window requests a set simultaneously. In the relaxed model, any requested
expert may stay after use, including CPU picks, with no admission cost. Equal
size within a layer makes it optimal to retain the soonest next uses. Swapping
a later use for an earlier one cannot lose more than the one hit it gains.
The optimum bounds logical host misses only, never PCIe bytes or execution time.
"""
import csv
import sys
from itertools import combinations, product
from pathlib import Path

from maya_cache_replay import (DATA, IQ1, IQ2, MIXED, ROWS, RESIDENT_SLOTS,
                               LAYERS, pulls, read_trace, require)

OUT = DATA.with_name('maya-cache-oracle.csv')
CASES = [('transfer', 1), ('relaxed', 1), ('relaxed', 2)]


def simulate(groups, capacity, blob, limited):
    upcoming = {}
    future = []
    for i in reversed(range(len(groups))):
        future.append({e: upcoming.get(e, len(groups)) for e in groups[i]})
        for e in groups[i]:
            upcoming[e] = i
    cache = {}
    host = link = 0
    for use in reversed(future):
        missed = use.keys() - cache.keys()
        count = pulls(blob, len(missed))
        host += len(missed)
        link += count
        if limited:
            # Protect hits. Permit arbitrary ordering of the planned pulls.
            hits = cache.keys() & use.keys()
            candidates = (cache.keys() - hits) | set(sorted(missed, key=lambda e: (use[e], e))[:count])
        else:
            hits = set()
            candidates = cache.keys() | missed
        cache.update(use)
        keep = sorted(candidates, key=lambda e: (cache[e], e))[:capacity - len(hits)]
        cache = {e: cache[e] for e in hits.union(keep)}
        require(len(cache) <= capacity, 'capacity')
    return host, link


def exhaustive(groups, capacity):
    states = {frozenset(): 0}
    for group in groups:
        new = {}
        for old, cost in states.items():
            total = cost + len(group - old)
            eligible = old | group
            for subset in combinations(eligible, min(capacity, len(eligible))):
                key = frozenset(subset)
                new[key] = min(total, new.get(key, total))
        states = new
    return min(states.values())


def verify():
    choices = [{0}, {1}, {2}, {0, 1}, {1, 2}, {0, 2}]
    for groups in product(choices, repeat=4):
        for size in (1, 2):
            require(simulate(groups, size, IQ1, False)[0] == exhaustive(groups, size), 'oracle')
    require(simulate([{0, 1}, {0, 1}], 1, IQ1, True) == (3, 1), 'transfer cap')


def record(mode, scale, h1, h2, p1, p2):
    require(0 <= p1 <= h1 and 0 <= p2 <= h2, 'invalid totals')
    def mb(a, b):
        return f'{(IQ1*a + IQ2*b)/(ROWS*1e6):.2f}'
    return dict(model=mode, dynamic_slots=(RESIDENT_SLOTS-LAYERS)*scale, rows=ROWS,
                host_iq1=h1, host_iq2=h2, pulls_iq1=p1, pulls_iq2=p2,
                host_MB_per_row=mb(h1, h2), planned_MB_per_row=mb(p1, p2))


def replay(path):
    headers, windows, _ = read_trace(path.read_bytes())
    totals = [[0]*4 for _ in CASES]
    for layer, initial in enumerate(headers):
        groups = [set(counts) - {initial[0]} for _, counts, _ in windows[layer]]
        idx = int(layer in MIXED)
        for sums, (mode, scale) in zip(totals, CASES, strict=True):
            h, p = simulate(groups, (len(initial)-1)*scale, (IQ1, IQ2)[idx], mode == 'transfer')
            sums[idx] += h
            sums[idx+2] += p
    for case, values in zip(CASES, totals, strict=True):
        yield record(*case, *values)


def check():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    for case, row in zip(CASES, rows, strict=True):
        expected = record(*case, *(int(row[k]) for k in ('host_iq1','host_iq2','pulls_iq1','pulls_iq2')))
        require(row == {k: str(v) for k,v in expected.items()}, 'oracle table')
    for key in ('host_iq1','host_iq2'):
        require(int(rows[2][key]) <= int(rows[1][key]) <= int(rows[0][key]), 'miss ordering')
    return rows


if __name__ == '__main__':
    verify()
    rows = list(replay(Path(sys.argv[1]))) if len(sys.argv) > 1 else check()
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
