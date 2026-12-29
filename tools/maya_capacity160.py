#!/usr/bin/env python3
"""Fit a per-format cache allocation on a chronological prefix of a private route capture.

No model, server, GPU or network. The public default validates both tables. Use --trace
to replay locally with NumPy. Only layer counts and slot totals leave this process.
"""
import argparse
import csv
import io
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_layer_budget import STEP, TABLE
from maya_policy import STRIDE, balance, ranking, shortlists, size
from maya_policy_replay import BLOCKS_CSV, FOLDS, LAYERS_CSV, Work, fixed_order, load, traffic, write

CURVES = LAYERS_CSV.with_name('maya-capacity160-curves.csv')
COUNTS = LAYERS_CSV.with_name('maya-capacity160.csv')
SLOTS = range(8, 33)
FORMATS = (IQ1, IQ2)
POLICIES = ('rank131', 'votes')
LAY = range(LAYERS)


def solve(costs, total):
    """Minimize pulls, then host misses, squared distance to an even split, then the slot vector."""
    n = len(costs)
    require(n and all(row for row in costs), 'empty curves')
    # Only partial assignments which can still spend the exact budget survive.
    lo, hi = sum(map(min, costs)), sum(map(max, costs))
    states = {0: (0, 0, 0, ())}
    for row in costs:
        lo -= min(row)
        hi -= max(row)
        new = {}
        for used, (pulls, host, distance, path) in states.items():
            for slots, (dp, dh) in row.items():
                target = used + slots
                if lo <= total - target <= hi:
                    key = pulls + dp, host + dh, distance + (n*slots-total)**2, path + (slots,)
                    if target not in new or key < new[target]:
                        new[target] = key
        states = new
    require(total in states, 'infeasible slot budget')
    return states[total][-1]


def allocation(base, curves):
    out = list(base)
    require(len(base) == LAYERS and all(x in SLOTS for x in base), 'unrecognized allocation')
    for blob in FORMATS:
        ids = [i for i in LAY if size(i) == blob]
        cap = sum(base[i] for i in ids)
        field = [{r['slots']: (r['pulls'], r['host']) for r in curves if r['layer'] == i} for i in ids]
        require(all(set(row) == set(SLOTS) for row in field), 'missing training capacities')
        for layer, slots in zip(ids, solve(field, cap)):
            out[layer] = slots
    require(sum(out) == 767 and sum(v*size(i) for i, v in enumerate(out)) == 5453383680, 'capacity drift')
    return out


def train(headers, prefix, name):
    """The training rule uses past frequency, with no learned ranks and no evaluation visits."""
    curves = []
    for layer, (header, visits) in enumerate(zip(headers, prefix)):
        for slots in SLOTS:
            host, pulls, _ = replay_layer(header, visits, size(layer), 'lfu', 32, True, slots)
            curves.append(dict(fold=name, layer=layer, slots=slots, host=host, pulls=pulls))
    return curves


def evaluate(headers, prefix, test, name, caps):
    # Derive the same two independent rankings used to measure the original and even allocations.
    choices = list(shortlists(test))
    counts = []
    for layer, (header, windows) in enumerate(zip(headers, test)):
        fixed = fixed_order(prefix[layer], windows)

        def rank(t, e, f, last=None):
            return fixed[t][e] + 512*f

        votes = ranking(windows, (row[layer // STRIDE] for row in choices))
        for label, score in zip(POLICIES, (rank, votes)):
            probe = Work(windows, size(layer))
            host, pulls, _ = replay_layer(header, windows, size(layer), 'lfu', 32, True, caps[layer],
                                          probe=probe, retention=score, promote=score)
            rows, h, p, cpu = map(sum, zip(*probe.groups.values()))
            require((host, pulls) == (h, p), 'inconsistent work counts')
            counts.append(dict(fold=name, layer=layer, policy=label, slots=caps[layer], rows=rows,
                               host=host, pulls=pulls, cpu_picks=cpu))
    return counts


def replay(path):
    headers, windows, _ = read_trace(path.read_bytes())
    base = [len(h)-1 for h in headers]
    curves, counts = [], []
    for name, start, end in FOLDS:
        prefix = [layer[:start] for layer in windows]
        training = train(headers, prefix, name)
        slots = allocation(base, training)
        held = [layer[start:end] for layer in windows]
        curves.extend(training)
        counts.extend(evaluate(headers, prefix, held, name, slots))
        print('Replayed', name, file=sys.stderr, flush=True)
    return curves, counts


def check(curves, counts):
    ref, blocks = load(LAYERS_CSV), load(BLOCKS_CSV)
    base = [r['slots'] for r in ref if r['policy'] == 'rank131']
    even = balance(base)
    budget = load(TABLE)
    require([(r['layer'], r['slots']) for r in budget] == list(enumerate(base)), 'control layout mismatch')
    require([(r['fold'], r['layer'], r['slots']) for r in curves] ==
            [(n, i, s) for n, _, _ in FOLDS for i in LAY for s in SLOTS], 'unexpected curve cells')
    require([(r['fold'], r['layer'], r['policy']) for r in counts] ==
            [(n, i, p) for n, _, _ in FOLDS for i in LAY for p in POLICIES], 'unexpected evaluation cells')
    for name, start, end in FOLDS:
        train_rows = [r for r in curves if r['fold'] == name]
        require(all(0 <= r['pulls'] <= min(16*start, r['host']) and r['host'] <= 96*start
                    for r in train_rows), 'invalid training counts')
        if name == 'held':
            pulls = {(r['layer'], r['slots']): r['pulls'] for r in train_rows}
            for i, control in enumerate(budget):
                for delta, label in ((-STEP, 'less'), (0, 'base'), (STEP, 'more')):
                    require(pulls[i, base[i]+delta] == control['train_'+label+'_pulls'],
                            'training mismatch with the three reference capacities')
        caps = allocation(base, train_rows)
        moved = sum(max(0, dst-src) for src, dst in zip(base, caps))
        for fmt in FORMATS:
            def goal(slots):
                return sum(r['pulls'] for r in train_rows if size(r['layer']) == fmt and r['slots'] == slots[r['layer']])
            require(goal(caps) <= min(goal(base), goal(even)), 'training objective regressed')
        for policy in POLICIES:
            group = [r for r in counts if r['fold'] == name and r['policy'] == policy]
            comparisons = [[r for r in blocks if r['fold'] == name and r['policy'] == policy+suffix]
                           for suffix in ('', '_even')]
            rows, = {r['rows'] for r in group}
            require(all(sum(r['rows'] for r in control if r['blob'] == fmt) == rows
                        for control in comparisons for fmt in FORMATS), 'inconsistent rows')
            for i, r in enumerate(group):
                require(r['slots'] == caps[i] and 0 <= r['pulls'] <= min(16*(end-start), r['host']) and
                        r['host'] - r['pulls'] <= r['cpu_picks'] <= 6*rows-r['pulls'], 'invalid evaluation')
                if name == 'held':
                    for other in ref:
                        if (other['layer'] == i and other['policy'] in (policy, policy+'_even') and
                                other['slots'] == caps[i]):
                            require(traffic([r]) == traffic([other]), 'unchanged layer mismatch')
            print(name, policy, rows, 'rows,', moved, 'moved', file=sys.stderr)
            for label, items in zip(('base', 'even', 'fit'), [*comparisons, group]):
                host, link, cpu = traffic(items)
                print(f'  {label} {host/rows/1e6:.3f} host MB/row {link/rows/1e6:.3f} PCIe MB/row {cpu} CPU picks',
                      file=sys.stderr)


def verify(curves, counts):
    for path, data, fields in ((CURVES, curves, ('fold', 'layer', 'slots', 'host', 'pulls')),
                               (COUNTS, counts, ('fold', 'layer', 'policy', 'slots', 'rows', 'host', 'pulls', 'cpu_picks'))):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
        require(buf.getvalue().encode('ascii') == path.read_bytes(), 'public replay mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='optional private route71 input')
    parser.add_argument('--curves', action='store_true', help='print training table instead of held counts')
    parser.add_argument('--verify', action='store_true', help='check both CSVs and compare to fresh counts if --trace is supplied')
    args = parser.parse_args()
    curves, counts = replay(args.trace) if args.trace else (load(CURVES), load(COUNTS))
    check(curves, counts)
    if args.verify:
        verify(curves, counts)
    else:
        write(curves if args.curves else counts)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        sys.exit('Capacity replay failed. Check the route capture and aggregate controls.')
