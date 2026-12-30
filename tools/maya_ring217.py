#!/usr/bin/env python3
"""Replay conditional prompt-ring reuse on the same trunk routes as rank 131."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, LAYERS, MIXED, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import BLOCKS_CSV, FOLDS, LAYERS_CSV, fixed_order, load as reference, write
from maya_value187 import cost

DATA = BLOCKS_CSV.with_name('maya-ring217.csv')
MODES = ('guarded', 'continuous')
VICTIMS = ('first', 'last', 'rank')
DIRECT = ('direct40', 'direct52')
POLICIES = ('control', *VICTIMS, *DIRECT)
FIELDS = ('visits', 'rows', 'host', 'pulls', 'admissions', 'cpu_picks', 'retired',
          'evicting', 'hits', 'saves', 'split_us', 'saved_us')
KEYS = ('fold', 'mode', 'policy', 'band', 'blob')
BANDS = ('1', '2-6', '7-16')
SLOTS = 52


def band(width):
    require(1 <= width <= 16, 'unexpected width')
    return '1' if width == 1 else '2-6' if width <= 6 else '7-16'


def extra(policy, blob):
    return int(policy != 'control') + int(policy == 'direct52' and blob == IQ2)


def saving(blob, missing, n):
    """Remove at most one PCIe pull, holding CPU assignments and GPU work fixed."""
    if not n:
        return 0
    cpu, call, per, request, gpu = COSTS[blob]
    host = call + cpu*(missing-n) if n < missing else 0
    link = request + per*(n-1) if n > 1 else 0
    return cost(blob, missing) - (max(host, link) + gpu*n)


class Victim:
    """One secondary tag. The original slot and transfer orders never change."""
    def __init__(self, policy):
        self.policy = policy
        self.tag = None

    def update(self, selected, displaced, rank):
        if not displaced:
            return 0, 0
        if self.tag in selected:
            require(len(displaced) == len(selected), 'secondary tag with vacant slots')
            self.tag = displaced[selected.index(self.tag)]
            return 1, 0
        new = displaced[0] if self.policy == 'first' else displaced[-1]
        if self.policy == 'rank' and self.tag is not None and rank(new) <= rank(self.tag):
            return 0, 0
        self.tag = new
        return 0, 1


class Layout:
    """Maintain physical slot ownership alongside the shared logical planner."""
    def __init__(self, windows, blob, rank, mode, policy):
        self.windows, self.blob, self.rank = windows, blob, rank
        self.mode, self.policy = mode, policy
        self.borrowed = set()
        self.victims = {k: Victim(k) for k in VICTIMS} if policy == 'control' else {}
        self.tally = defaultdict(lambda: [0]*len(FIELDS))

    def begin(self, t, width, capacity):
        self.active = self.mode == 'continuous' or band(width) == '2-6'
        self.cap = capacity
        retired = ()
        if not self.active:
            for v in self.victims.values():
                v.tag = None
            retired = tuple(self.borrowed)
            self.borrowed.clear()
        self.removed = len(retired)
        return capacity + self.active * extra(self.policy, self.blob), retired

    def land(self, t, cache, past, candidates, planned, selected, displaced):
        width, counts, _ = self.windows[t]
        n = len(candidates)
        require(selected == candidates[:len(selected)] and planned == pulls(self.blob, n), 'selection drift')
        require(self.borrowed <= cache and all(e in cache and e not in counts for e in displaced), 'ownership')
        # Fill regular holes first. Replacements inherit the physical slot of their own victim.
        free = len(selected) - len(displaced)
        regular = self.cap - (len(cache) - len(self.borrowed))
        require(0 <= regular <= self.cap and free >= 0, 'free slot mismatch')
        self.borrowed.update(selected[regular:free])
        for old, new in zip(displaced, selected[free:]):
            if old in self.borrowed:
                self.borrowed.remove(old)
                self.borrowed.add(new)
        require(len(self.borrowed) <= self.active * extra(self.policy, self.blob), 'ring overflow')
        cpu = sum(counts[e] for e in candidates[planned:])
        common = (1, width, n, planned, len(selected), cpu, self.removed, int(bool(displaced)))
        split, delta = cost(self.blob, n), saving(self.blob, n, planned)

        def record(key, hit, save):
            total = self.tally[key, band(width)]
            for j, v in enumerate((*common, hit, save, split, hit*delta)):
                total[j] += v

        record(self.policy, 0, 0)
        for key, victim in self.victims.items():
            require(victim.tag not in cache, 'shadowed primary entry')
            hit, save = victim.update(selected, displaced, lambda e: self.rank(t, e, past[e])) if self.active else (0, 0)
            require(victim.tag not in selected, 'duplicated secondary tag')
            record(key, hit, save)


def replay(trace):
    initial, windows, _ = read_trace(trace.read_bytes())
    original = [r for r in reference(LAYERS_CSV) if r['policy'] == 'rank131']
    require([len(h)-1 for h in initial] == [r['slots'] for r in original], 'starting allocation')
    public = defaultdict(lambda: [0]*len(FIELDS))
    for name, start, end in FOLDS:
        for i, header in enumerate(initial):
            group = windows[i][start:end]
            scores = fixed_order(windows[i][:start], group)
            blob = size(i)

            def rank(t, e, f, last=None):
                return scores[t][e] + 512*f

            for mode in MODES:
                for choice in ('control', *DIRECT):
                    layout = Layout(group, blob, rank, mode, choice)
                    counts = replay_layer(header, group, blob, 'lfu', 32, True, retention=rank, promote=rank,
                                          layout=layout)
                    check = [row for (key, _), row in layout.tally.items() if key == choice]
                    totals = tuple(map(sum, zip(*check)))
                    require(totals[2:5] == counts, 'accounting mismatch')
                    if name == 'held' and choice == 'control':
                        require(totals[1:6] == tuple(original[i][k] for k in FIELDS[1:6]), 'rank131 drift')
                    for (key, widths), row in layout.tally.items():
                        dst = public[name, mode, key, widths, blob]
                        for index, v in enumerate(row):
                            dst[index] += v
    return [dict(zip(KEYS + FIELDS, (*key, *row))) for key, row in sorted(public.items())]


def aggregate(rows):
    def total(field, byte_count=False):
        return sum(r[field] * (r['blob'] if byte_count else 1) for r in rows)

    return dict(pulls=total('pulls'), cpu=total('cpu_picks'), retired=total('retired'),
                hits=total('hits'), saves=total('saves'), link=total('pulls', True)-total('hits', True),
                extra_hbm=3*total('hits', True)+2*total('saves', True),
                split=total('split_us')-total('saved_us'))


def groups(rows):
    for fold, _, _ in FOLDS:
        for mode in MODES:
            arms = {p: aggregate([r for r in rows if (r['fold'], r['mode'], r['policy']) == (fold, mode, p)])
                    for p in POLICIES}
            yield fold, mode, arms



def load(path=DATA):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == KEYS + FIELDS, 'public columns')
        return [{k: v if k in KEYS[:4] else int(v) for k, v in r.items()} for r in reader]


def audit(rows):
    expected = sorted(product([f for f, _, _ in FOLDS], MODES, POLICIES, BANDS, (IQ1, IQ2)))
    require([tuple(r[k] for k in KEYS) for r in rows] == expected, 'missing, repeated or unsorted groups')
    cells = dict(zip(expected, rows))
    layers = {IQ1: LAYERS-len(MIXED), IQ2: len(MIXED)}
    widths = {'1': (1, 1), '2-6': (2, 6), '7-16': (7, 16)}
    for policy in POLICIES:
        require(sum(extra(policy, size(i)) for i in range(LAYERS)) <= SLOTS, 'ring size')
    for (fold, mode, p, b, blob), r in cells.items():
        require(all(type(r[k]) is int and r[k] >= 0 for k in FIELDS), 'invalid counter')
        ref = cells[fold, 'guarded', 'control', b, blob]
        count, n, h, transfers = (r[k] for k in FIELDS[:4])
        lo, hi = widths[b]
        require(count == ref['visits'] and n == ref['rows'] and 0 < lo*count <= n <= hi*count,
                'input coverage')
        require(r['evicting'] <= min(count, r['admissions']) and
                r['admissions'] <= transfers <= min(h, 16*count), 'transfer bounds')
        require(h-transfers <= r['cpu_picks'] <= 6*n-transfers, 'CPU assignments')
        require(r['hits'] + r['saves'] <= r['evicting'] and
                r['saved_us'] <= min(r['split_us'], r['hits']*sum(COSTS[blob][2:4])), 'exchange bounds')
        inactive = mode == 'guarded' and b != '2-6'
        if p not in VICTIMS or inactive:
            require(r['hits'] == r['saves'] == r['saved_us'] == 0, 'unexpected exchange')
        limit = extra(p, blob)*count if inactive and p in DIRECT else 0
        require(r['retired'] <= limit, 'invalid retirement')
        if p in VICTIMS or p == 'control':
            require(all(r[k] == ref[k] for k in FIELDS if k not in ('hits', 'saves', 'saved_us')),
                    'victim cache altered the main plan')
    previous = [r for r in reference(BLOCKS_CSV) if r['policy'] == 'rank131']
    for fold, start, end in FOLDS:
        for blob, depth in layers.items():
            block = {b: cells[fold, 'guarded', 'control', b, blob] for b in BANDS}
            require(sum(r['visits'] for r in block.values()) == (end-start)*depth, 'route length')
            for label, bands in [('1-6', BANDS[:2]), ('7-16', BANDS[2:])]:
                match = [r for r in previous if (r['fold'], r['widths'], r['blob']) == (fold, label, blob)]
                for field in ('rows', 'host', 'pulls', 'cpu_picks'):
                    require(sum(block[b][field] for b in bands) ==
                            sum(r[field] for r in match)*(depth if field == 'rows' else 1), 'rank131 control')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='optional original private routing capture')
    parser.add_argument('--csv', action='store_true', help='write the aggregate counters')
    args = parser.parse_args()
    public = load()
    audit(public)
    rows = replay(args.trace) if args.trace else public
    require(rows == public, 'routing replay differs from the public table')
    if args.csv:
        write(rows)
        return
    for fold, mode, arms in groups(rows):
        ref = arms['control']
        for policy, a in arms.items():
            if policy != 'control':
                print(f"{fold} {mode:10} {policy:8}  PCIe {a['link']/ref['link']-1:+.3%}  "
                      f"CPU picks {a['cpu']-ref['cpu']:+d}  modeled split {a['split']/ref['split']-1:+.3%}  "
                      f"additional swap traffic {a['extra_hbm']/1e9:.2f} GB")


if __name__ == '__main__':
    main()
