#!/usr/bin/env python3
"""Bound the cache-side effect of changing the prompt ring at startup."""
import argparse
from itertools import product
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, LAYERS_CSV, fixed_order, load as reference, write
from maya_ring217 import DATA as RING, SLOTS, groups, load as ring_rows
from maya_static171 import shipped_counts
from maya_value187 import cost

DATA = RING.with_name('maya-room219.csv')
RINGS = (52, 44, 36, 28, 20, 12, 4)
LIMIT = ((SLOTS-min(RINGS)+1)*IQ2 - 1) // IQ1
FIELDS = ('layer', 'delta', 'slots', 'host', 'pulls', 'admissions', 'cpu_picks', 'split_us')
CONTROL = [r for r in reference(LAYERS_CSV) if r['policy'] == 'rank131']


class Work:
    def __init__(self, windows, blob):
        self.windows = windows
        self.blob = blob
        self.split = self.cpu = 0

    def predict(self, t, cache, static, past):
        self.counts = self.windows[t][1]

    def score(self, candidates, planned):
        self.cpu += sum(self.counts[e] for e in candidates[planned:])
        self.split += cost(self.blob, len(candidates))


def replay(trace):
    initial, windows, _ = read_trace(trace.read_bytes())
    _, start, end = FOLDS[-1]
    require([len(h)-1 for h in initial] == [r['slots'] for r in CONTROL], 'starting allocation')
    for i, header in enumerate(initial):
        group = windows[i][start:end]
        scores = fixed_order(windows[i][:start], group)
        blob = size(i)

        def rank(t, e, f, last=None):
            return scores[t][e] + 512*f

        for delta in range(-int(blob == IQ1), LIMIT+1):
            slots = len(header)-1+delta
            work = Work(group, blob)
            counts = replay_layer(header, group, blob, 'lfu', 32, True, capacity=slots,
                                  probe=work, retention=rank, promote=rank)
            yield dict(zip(FIELDS, (i, delta, slots, *counts, work.cpu, work.split)))


def check_seed(maya):
    # One device, no draft or staging charge left to pay. Reproduce the
    # smoothed share-per-byte queue with larger layer index winning ties.
    counts = list(struct.iter_unpack('<384I', shipped_counts(maya)))[:LAYERS]
    require(len(counts) == LAYERS and all(map(sum, counts)), 'empty seed')
    mass = list(map(sum, counts))
    queue = sorted(((.9*(counts[i][e]/mass[i])+.1/384)/size(i), i)
                   for i, e in product(range(LAYERS), range(384)))
    base = [r['slots']+2 for r in CONTROL]
    room = sum(n*size(i) for i, n in enumerate(base))
    placed = [0]*LAYERS
    while queue and room >= IQ1:
        _, i = queue.pop()
        if size(i) <= room:
            placed[i] += 1
            room -= size(i)
    require((sum(base), sum(placed), room, sum(abs(x-y) for x, y in zip(base, placed))) ==
            (847, 849, 184320, 164), 'shipped profile sensitivity')
    print('PASS  shipped seed uses 849 trunk slots at the 847-slot reference budget of 6,024,038,400 bytes',
          file=sys.stderr)


def bounds(costs, limit=LIMIT):
    """Min/max each metric separately by net slot count and removal flag."""
    z = (0,)*len(next(iter(costs[0].values())))
    states = {(0, 0): (z, z)}
    for row in costs:
        nxt = {}
        for (total, removed), (low, high) in states.items():
            for delta, d in row.items():
                key = total + delta, removed + (delta < 0)
                if key[0]+key[1] > limit or key[1] > 1:
                    continue
                a = tuple(x+y for x, y in zip(low, d))
                b = tuple(x+y for x, y in zip(high, d))
                if key in nxt:
                    old, new = nxt[key]
                    a = tuple(map(min, old, a))
                    b = tuple(map(max, new, b))
                nxt[key] = a, b
        states = nxt
    return states


def eligible(released, added, removed):
    # The old and new unused balances are both strictly below the light unit.
    # Dropping an old light slot requires that it followed a rejected heavy slot.
    return -IQ1 < added-released < (IQ2-IQ1 if removed else IQ1)


def changes(rows):
    by_layer = [dict() for _ in range(LAYERS)]
    for r in rows:
        layer = r['layer']
        by_layer[layer][r['delta']] = r['pulls']*size(layer), r['cpu_picks'], r['split_us']
    totals = tuple(map(sum, zip(*(c[0] for c in by_layer))))
    deltas = [{d: tuple(x-y for x, y in zip(v, c[0])) for d, v in c.items()} for c in by_layer]
    return totals, deltas


def envelope(rows):
    base, deltas = changes(rows)
    left, right = [bounds([d for i, d in enumerate(deltas) if size(i) == blob]) for blob in (IQ1, IQ2)]
    for ring in RINGS[1:]:
        result = []
        for (a, lost), (lo, hi) in left.items():
            for (b, _), (l, h) in right.items():
                if eligible((SLOTS-ring)*IQ2, a*IQ1+b*IQ2, lost):
                    result.append((a+b, *(x+y for x, y in zip(lo, l))))
                    result.append((a+b, *(x+y for x, y in zip(hi, h))))
        yield ring, base, tuple(map(min, zip(*result))), tuple(map(max, zip(*result)))


def audit(rows):
    expected = [(i, n) for i in range(LAYERS) for n in range(-int(size(i) == IQ1), LIMIT+1)]
    require(LIMIT == 54 and IQ1 < IQ2 < 2*IQ1 and SLOTS == RINGS[0], 'placement assumptions')
    require(all(tuple(r) == FIELDS for r in rows) and
            [(r['layer'], r['delta']) for r in rows] == expected, 'capacity table coverage')
    for r in rows:
        base = CONTROL[r['layer']]
        require(all(type(v) is int for v in r.values()) and r['slots'] == base['slots'] + r['delta'] and
                0 < r['slots'] < 382 and 0 <= r['admissions'] <= r['pulls'] <= min(1815*16, r['host']) and
                r['host']-r['pulls'] <= r['cpu_picks'] <= 6*base['rows']-r['pulls'] and r['split_us'] > 0,
                'per-layer bounds')
        if not r['delta']:
            require(all(r[k] == base[k] for k in FIELDS[2:-1]), 'control drift')
    # The uninterrupted placement in 218 has a second implementation with temporary slot tracking.
    arms = next(a for name, mode, a in groups(ring_rows()) if name == 'held' and mode == 'continuous')
    base, deltas = changes(rows)
    for name in ('control', 'direct40', 'direct52'):
        steps = [int(name != 'control') + int(name == 'direct52' and size(i) == IQ2) for i in range(LAYERS)]
        total = tuple(map(sum, zip(base, *(d[s] for d, s in zip(deltas, steps)))))
        require(total == tuple(arms[name][key] for key in ('link', 'cpu', 'split')), 'continuous replay drift')


def reductions():
    rows = reference(DATA.with_name('maya-room219-order.csv'))
    require([r['slots'] for r in rows] == list(RINGS), 'ring order')
    for r in rows:
        width = r['slots']//2
        require(r['batches'] == (312+width-1)//width and r['values'] == 6656 and
                r['fixed_changed'] == 0 and r['fixed_vs_original'] == 3060 and
                0 <= r['fp32_changed'] <= r['values'] and
                (r['fp32_changed'] == 0) == (r['slots'] == SLOTS), 'reduction controls')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='optional original private routing capture')
    parser.add_argument('--maya', type=Path, help='optional local Maya repository with the public seed')
    parser.add_argument('--csv', action='store_true', help='write the per-layer capacity curves')
    args = parser.parse_args()
    public = reference(DATA)
    audit(public)
    reductions()
    if args.maya:
        check_seed(args.maya)
    rows = list(replay(args.trace)) if args.trace else public
    require(rows == public, 'routing replay differs from the public table')
    if args.csv:
        write(rows)
        return
    print('Prompt slots, MiB setting, additional dynamic slots, reductions in planned bytes, CPU picks, split model')
    for ring, base, lo, hi in envelope(rows):
        mb = (ring*IQ2 + (1 << 20)-1) >> 20
        print(f'{ring:2}  {mb:3}  {lo[0]:2}..{hi[0]:2}  {-hi[1]/1e9:5.2f}..{-lo[1]/1e9:5.2f} GB  '
              f'{-hi[2]:4}..{-lo[2]:5}  {-hi[3]/base[2]:.3%}..{-lo[3]/base[2]:.3%}')


if __name__ == '__main__':
    main()
