#!/usr/bin/env python3
"""Compare cross-format allocations using only preceding routing windows."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_capacity160 as cap
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, require
from maya_policy import size
from maya_policy_replay import FOLDS, LAYERS_CSV, load, traffic, write

BUDGET = 5_453_383_680
ARMS = ('fixed', 'exact', 'limit')
DATA = LAYERS_CSV.with_name('maya-capacity215.csv')
LAY = range(LAYERS)


def frontier(costs):
    """For every feasible slot sum, minimize pulls, misses and distance to an even layout."""
    states = {0: (0, 0, 0, ())}
    for row in costs:
        next_states = {}
        for used, (pulls, host, distance, path) in states.items():
            for slots, (dp, dh) in row.items():
                total = used + slots
                # For a fixed number of slots, minimizing sum of squares minimizes variance.
                v = pulls + dp, host + dh, distance + slots**2, path + (slots,)
                if total not in next_states or v < next_states[total]:
                    next_states[total] = v
        states = next_states
    require(states and costs, 'empty frontier')
    return states


def fit(curves):
    by_size = {}
    for blob in (IQ1, IQ2):
        ids = [i for i in LAY if size(i) == blob]
        costs = [{r['slots']: (r['pulls'], r['host']) for r in curves if r['layer'] == i} for i in ids]
        require(all(set(row) == set(cap.SLOTS) for row in costs), 'missing capacity options')
        by_size[blob] = ids, frontier(costs)
    light, left = by_size[IQ1]
    heavy, right = by_size[IQ2]
    choices = {k: [] for k in ARMS}
    for m, (dp, dh, dd, _) in right.items():
        limit = (BUDGET - m*IQ2) // IQ1
        for n in range(min(left), min(max(left), limit)+1):
            p, h, d, _ = left[n]
            free = BUDGET - n*IQ1 - m*IQ2
            key = p*IQ1+dp*IQ2, h*IQ1+dh*IQ2, free, d+dd, n, m
            choices['limit'].append(key)
            if free == 0:
                choices['exact'].append(key)
                if (n, m) == (561, 206):
                    choices['fixed'].append(key)
    out = {}
    for name in ARMS:
        _, _, _, _, n, m = min(choices[name])
        layout = dict(zip(light, left[n][-1]))
        layout.update(zip(heavy, right[m][-1]))
        out[name] = [layout[i] for i in LAY]
    return out


def replay(trace, layouts):
    headers, windows, _ = read_trace(trace.read_bytes())
    require([len(h)-1 for h in headers] == [r['slots'] for r in load(LAYERS_CSV) if r['policy'] == 'rank131'],
            'wrong starting allocation')
    out = []
    for name, start, end in FOLDS:
        prefix = [group[:start] for group in windows]
        test = [group[start:end] for group in windows]
        out.extend(cap.evaluate(headers, prefix, test, name, layouts[name]))
    return out


def summary(base, new):
    """Report the cancelling halves separately. Also used by the chart generator."""
    for name, _, _ in FOLDS:
        for policy in cap.POLICIES:
            left, right = [[r for r in group if r['fold'] == name and r['policy'] == policy]
                           for group in (base, new)]
            require(all([r['layer'] for r in side] == list(LAY) for side in (left, right)), 'layer order')
            rows, = {r['rows'] for r in left + right}
            old, trial = traffic(left), traffic(right)
            diffs = [traffic(right[j:j+20])[1] - traffic(left[j:j+20])[1] for j in (0, 20)]
            require(sum(diffs) == trial[1]-old[1], 'halves mismatch')
            yield name, policy, rows, diffs, old, trial


def allocations(base):
    curves = load(cap.CURVES)
    require([(r['fold'], r['layer'], r['slots']) for r in curves] ==
            [(n, i, s) for n, _, _ in FOLDS for i in LAY for s in cap.SLOTS], 'unexpected training table')
    out = {}
    for name, start, _ in FOLDS:
        prefix = [r for r in curves if r['fold'] == name]
        require(all(0 <= r['pulls'] <= min(16*start, r['host']) for r in prefix), 'invalid training counts')
        design = fit(prefix)
        control = [r['slots'] for r in base if r['fold'] == name and r['policy'] == 'rank131']
        require(design['fixed'] == control == design['exact'], 'fixed or exact-budget decision changed')
        slots = out[name] = design['limit']
        require(all(s in cap.SLOTS for s in slots), 'unsupported layer size')
        n, m = [sum(slots[i] for i in LAY if size(i) == blob) for blob in (IQ1, IQ2)]
        require((n, m) == ((520, 243) if name == 'dev2' else (530, 234)), 'unexpected mix')
        require(0 <= BUDGET - IQ1*n - IQ2*m < IQ1, 'over budget or left a usable slot')
    return out


def audit(base, rows, layouts):
    require(len(base) == len(rows) == LAYERS * len(FOLDS) * len(cap.POLICIES), 'incomplete replay')
    lengths = {name: end - start for name, start, end in FOLDS}
    for ref, row in zip(base, rows):
        require(all(row[k] == ref[k] for k in ('fold', 'layer', 'policy', 'rows')), 'row keys')
        require(row['slots'] == layouts[row['fold']][row['layer']], 'reseated layer')
        require(0 <= row['pulls'] <= min(16*lengths[row['fold']], row['host']) and
                row['host']-row['pulls'] <= row['cpu_picks'] <= 6*row['rows']-row['pulls'], 'invalid work counts')
        if row['slots'] == ref['slots']:
            require(row == ref, 'unchanged layer must reproduce the existing replay')
    for name, policy, n, halves, ref, trial in summary(base, rows):
        require(halves[0] < 0 < halves[1] and trial[2] > ref[2], 'review CPU or half-layer result')
        require((trial[1] > ref[1]) == (name == 'dev2'), 'review transfer direction')
        print(f'{name} {policy}: {n} rows, {ref[1]/n/1e6:.4f} to {trial[1]/n/1e6:.4f} MB/row, '
              f'{trial[2]-ref[2]:+d} CPU picks', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='optional original private routing capture')
    parser.add_argument('--csv', action='store_true', help='write the numeric per-layer table to stdout')
    args = parser.parse_args()
    base = load(cap.COUNTS)
    slots = allocations(base)
    rows = replay(args.trace, slots) if args.trace else load(DATA)
    audit(base, rows, slots)
    if args.trace:
        require(rows == load(DATA), 'route replay drift')
    if args.csv:
        write(rows)


if __name__ == '__main__':
    main()
