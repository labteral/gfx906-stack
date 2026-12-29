"""Reproduce the causal policy comparison or verify its public counts."""
import argparse
import csv
import sys
from itertools import repeat
from pathlib import Path

from maya_cache_replay import (IQ1, IQ2, LAYERS, RESIDENT_SLOTS, read_trace,
                               pulls, replay_layer, require)
from maya_policy import STRIDE, balance, ranking, shortlists, size
from maya_retention import CUT, OUT as REFERENCE, features

LAYERS_CSV = REFERENCE.with_name('maya-policy.csv')
BLOCKS_CSV = REFERENCE.with_name('maya-policy-blocks.csv')
BLOCK = CUT // 3
FOLDS = (('dev1', BLOCK, 2*BLOCK), ('dev2', 2*BLOCK, CUT), ('held', CUT, 2*CUT))
POLICIES = ('rank131', 'rank256', 'recent', 'victims', 'ties', 'votes', 'rank131_even', 'votes_even')


def fixed_order(train, test):
    """Same fixed-point ridge as trial 131, with a variable prefix for development."""
    import numpy as np
    x = features(train)
    n = len(x) - 4
    require(n > 0, 'short training prefix')
    target = sum(x[j:j+n] for j in range(1, 5))
    center = x[:n].mean(axis=0)
    z = x[:n] - center
    mean = target.mean(axis=0)
    w = np.linalg.solve(z.T @ z + 128*np.eye(384), z.T @ (target - mean))
    table = np.rint(np.vstack((mean - center @ w, w))*4096)
    require(abs(table).max() < 32768, 'fixed point overflow')
    return (features(test) @ table[1:] + table[0]).astype('int32').tolist()


class Work:
    """Observe the original planner after sorting. Never mutate its picks."""

    def __init__(self, windows, blob):
        self.windows = windows
        self.blob = blob
        self.groups = {}

    def predict(self, t, cache, static, past):
        self.t = t
        self.misses = self.windows[t][1].keys() - cache - {static}

    def score(self, candidates, planned):
        width, counts, _ = self.windows[self.t]
        # Account for the exact routed work, including repeated uses. This
        # observer cannot change cache decisions or the planner's input.
        require(sum(counts.values()) == 6*width, 'incomplete route')
        require(len(candidates) == len(self.misses) and set(candidates) == self.misses,
                'missing or duplicated expert')
        require(planned == pulls(self.blob, len(self.misses)), 'unexpected transfer count')
        require(all(counts[a] >= counts[b] for a, b in zip(candidates, candidates[1:])),
                'multiplicity changed')
        group = (self.t // BLOCK, '1-6' if width <= 6 else '7-16')
        row = self.groups.setdefault(group, [0, 0, 0, 0])
        row[0] += width
        row[1] += len(candidates)
        row[2] += planned
        row[3] += sum(counts[e] for e in candidates[planned:])


def fold(headers, windows, name, start, end):
    original = [len(header)-1 for header in headers]
    even = balance(original)
    test = [layer[start:end] for layer in windows]
    # No training data in the proposed policy. Reset history and slots together.
    lists = list(shortlists(test))
    detail, blocks = [], {}
    for layer, header in enumerate(headers):
        group = test[layer]
        blob = size(layer)
        fixed = fixed_order(windows[layer][:start], group)

        def control(t, e, f, last=None):
            return fixed[t][e] + 512*f

        def half(t, e, f, last=None):
            return fixed[t][e] + 256*f

        recent = ranking(group, repeat((), len(group)))
        votes = ranking(group, (row[layer // STRIDE] for row in lists))
        for policy, victim, tie in (
                ('rank131', control, control), ('rank256', half, half),
                ('recent', recent, recent), ('victims', votes, control),
                ('ties', control, votes), ('votes', votes, votes),
                ('rank131_even', control, control), ('votes_even', votes, votes)):
            slots = (even if policy.endswith('_even') else original)[layer]
            probe = Work(group, blob)
            h, p, a = replay_layer(header, group, blob, 'lfu', 32, True, slots,
                                   probe=probe, retention=victim, promote=tie)
            rows, host, pulls, cpu = map(sum, zip(*probe.groups.values()))
            require((host, pulls) == (h, p), 'planner accounting')
            detail.append(dict(layer=layer, policy=policy, slots=slots, rows=rows,
                               host=h, pulls=p, admissions=a, cpu_picks=cpu))
            for (block, widths), counts in probe.groups.items():
                key = (block, widths, blob, policy)
                sums = blocks.setdefault(key, [counts[0], 0, 0, 0])
                require(sums[0] == counts[0], 'layer rows')
                for i in range(1, 4):
                    sums[i] += counts[i]
    summary = [dict(fold=name, block=b, widths=w, blob=fmt, policy=m, rows=n,
                    host=h, pulls=p, cpu_picks=c)
               for (b, w, fmt, m), (n, h, p, c) in sorted(blocks.items())]
    return detail, summary


def traffic(rows):
    """Return logical host bytes, planned PCIe bytes and CPU expert-row pairs."""
    host = link = cpu = 0
    for row in rows:
        blob = row['blob'] if 'blob' in row else size(row['layer'])
        host += row['host'] * blob
        link += row['pulls'] * blob
        cpu += row['cpu_picks']
    return host, link, cpu


def describe(blocks, label):
    rows = [r for r in blocks if r['fold'] == label]
    control = [r for r in rows if r['policy'] == 'rank131']
    n = sum(r['rows'] for r in control if r['blob'] == IQ1)
    _, base_link, base_cpu = traffic(control)
    for method in POLICIES:
        items = [r for r in rows if r['policy'] == method]
        h, p, cpu = traffic(items)
        print(f'{label} {method:12} {n} rows  host {h/n/1e6:.3f}  PCIe {p/n/1e6:.3f} MB/row '
              f'({p/base_link-1:+.2%})  {cpu} CPU picks ({cpu/base_cpu-1:+.2%})', file=sys.stderr)


def load(path):
    with path.open(newline='') as f:
        return [{k: v if k in ('policy', 'fold', 'widths') else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def check(detail, blocks):
    """Audit budgets, fixed controls, work bounds and both views of the suffix."""
    with REFERENCE.open(newline='') as f:
        ref = [r for r in csv.DictReader(f) if r['method'] == 'fixed_order']
    with REFERENCE.with_name('maya-admission.csv').open(newline='') as f:
        half = [r for r in csv.DictReader(f) if r['weight'] == '256' and r['margin'] == 'always']
    require(len(ref) == len(half) == LAYERS, 'reference layers')
    base = [int(r['slots']) for r in ref]
    even = balance(base)
    require(sum(base) == RESIDENT_SLOTS - LAYERS, 'total slots')
    require(sum(n * size(i) for i, n in enumerate(base)) == 5_453_383_680, 'dynamic bytes')
    require(len(detail) == LAYERS * len(POLICIES), 'layer count')
    for j, r in enumerate(detail):
        i, m = divmod(j, len(POLICIES))
        policy = POLICIES[m]
        slots = (even if policy.endswith('_even') else base)[i]
        require((r['layer'], r['policy'], r['slots']) == (i, policy, slots), 'layer layout')
        require(r['rows'] == int(ref[i]['rows']) == 6255, 'row budget')
        if policy in ('rank131', 'rank256'):
            control = (ref if policy == 'rank131' else half)[i]
            require(all(r[k] == int(control[k]) for k in
                        ('layer', 'slots', 'rows', 'host', 'pulls', 'admissions')), 'control mismatch')
        require(0 <= r['admissions'] <= r['pulls'] <= r['host'] <= 6*r['rows'], 'layer counts')
        require(r['host'] - r['pulls'] <= r['cpu_picks'] <= 6*r['rows'] - r['pulls'], 'CPU work')
    groups = {}
    for r in blocks:
        key = (r['fold'], r['block'], r['widths'], r['blob'], r['policy'])
        require(key not in groups, 'duplicate block')
        groups[key] = r
    expected = set()
    for (name, start, end), rows in zip(FOLDS, (3405, 1893, 6255), strict=True):
        total = 0
        for b in range((end-start)//BLOCK):
            require((name, b, '1-6', IQ1, 'rank131') in groups, 'missing block')
            for widths in ('1-6', '7-16'):
                # Absent width groups contribute no rows in either format.
                if (name, b, widths, IQ1, 'rank131') not in groups:
                    continue
                count = groups[name, b, widths, IQ1, 'rank131']['rows']
                require(count > 0, 'empty block')
                total += count
                for blob in (IQ1, IQ2):
                    layers = sum(size(i) == blob for i in range(LAYERS))
                    for policy in POLICIES:
                        key = (name, b, widths, blob, policy)
                        expected.add(key)
                        r = groups[key]
                        require(r['rows'] == count, 'block rows')
                        limit = 6 * count * layers
                        require(0 <= r['pulls'] <= r['host'] <= limit, 'block counts')
                        require(r['host']-r['pulls'] <= r['cpu_picks'] <= limit-r['pulls'], 'block CPU')
        require(total == rows, 'fold rows')
    require(groups.keys() == expected, 'block layout')
    for policy in POLICIES:
        for blob in (IQ1, IQ2):
            by_layer = [r for r in detail if r['policy'] == policy and size(r['layer']) == blob]
            by_block = [r for r in blocks if r['fold'] == 'held' and r['policy'] == policy
                        and r['blob'] == blob]
            require(traffic(by_layer) == traffic(by_block), 'block totals')


def write(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', nargs='?', type=Path, help='local private route archive')
    parser.add_argument('--blocks', action='store_true', help='emit the block and width table')
    parser.add_argument('--verify', action='store_true', help='compare both tables with a fresh replay')
    args = parser.parse_args()
    if args.verify and not args.trace:
        parser.error('--verify requires the private archive')
    if args.trace:
        headers, windows, _ = read_trace(args.trace.read_bytes())
        blocks = []
        for spec in FOLDS:
            detail, parts = fold(headers, windows, *spec)
            blocks.extend(parts)
    else:
        detail, blocks = load(LAYERS_CSV), load(BLOCKS_CSV)
    check(detail, blocks)
    for name, _, _ in FOLDS:
        if name == 'held' or args.blocks or args.verify:
            describe(blocks, name)
    if args.verify:
        require(detail == load(LAYERS_CSV) and blocks == load(BLOCKS_CSV), 'replay mismatch')
        print('Both public tables match the fresh replay.', file=sys.stderr)
    else:
        write(blocks if args.blocks else detail)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        sys.exit(f'Replay failed ({type(error).__name__}). Check local input, dependencies and tables.')
