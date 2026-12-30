#!/usr/bin/env python3
"""Forecast one already-planned pull from completed adjacent-layer routes, CPU only."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, LAYERS, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, LAYERS_CSV, fixed_order, load as reference, write
from maya_ring217 import DATA as RING, BANDS, band, load as control, saving
from maya_value187 import cost

N = 2048
NEIGHBORS = 8
UNIT = 4096
DATA = RING.with_name('maya-look220.csv')
POLICIES = ('row', 'recent', 'past_pulls', 'support', 'strict', 'joint')
KEYS = ('fold', 'band', 'blob', 'policy')
BASE = ('visits', 'rows', 'host', 'pulls', 'cpu_picks', 'split_us')
FIELDS = BASE + ('issued', 'routed', 'on_plan', 'saved_us', 'replan_us')


def rows(picks):
    return [picks[j:j+6] for j in range(0, len(picks), 6)]


def masks(sets):
    """Match exactly 6, 5, 4 and 3 of the six experts, one bit per historical row."""
    a, b, c, d, e, f = sets
    u, v = a^b, d^e
    x, y = u^c, v^f
    h, k = (a & b) | (u & c), (d & e) | (v & f)
    carry = x & y
    one = x^y
    two = h^k^carry
    four = (h & k) | (carry & (h^k))
    return four & two, four & one, four & ~(one | two), two & one


class History:
    """One bounded index per source/target pair. Learn only after scoring."""
    def __init__(self):
        self.index = [0]*384
        self.mem = [None]*N
        self.pos = 0

    def append(self, source, target, plan):
        for q, dest in zip(rows(source), rows(target), strict=True):
            i = self.pos
            bit = 1 << i
            if self.mem[i] is not None:
                for e in self.mem[i][0]:
                    self.index[e] ^= bit
            self.mem[i] = q, dest, plan
            for e in q:
                self.index[e] |= bit
            self.pos = (i+1) % N

    def nearest(self, q):
        count = 0
        head = (1 << self.pos)-1
        for weight, group in zip((64, 16, 4, 1), masks(self.index[e] for e in q)):
            # Prefer the newest row at equal similarity, including after wrap.
            for keys in (group & head, group & ~head):
                while keys:
                    i = keys.bit_length()-1
                    keys ^= 1 << i
                    count += 1
                    yield weight, self.mem[i]
                    if count == NEIGHBORS:
                        return

    def votes(self, source, blocked):
        votes = {}
        for q in rows(source):
            best = list(self.nearest(q))
            total = sum(v for v, _ in best)
            for w, (_, dest, old) in best:
                add = (UNIT*w+total//2)//total
                for rank, e in enumerate(dest):
                    if e in blocked:
                        continue
                    a = votes.setdefault(e, [0, 0, 0])
                    a[0] += add
                    a[1] += add*(6-rank)
                    a[2] += add*(e in old)
        return votes

    def predict(self, source, blocked, past):
        votes = self.votes(source, blocked)
        if not votes:
            return dict.fromkeys(POLICIES)

        def score(e, order, paid, freq):
            v, r, h = votes[e]
            return 100*v + order*r + paid*h + freq*past[e]*UNIT, r, -e

        row, recent, paid = [max(votes, key=lambda e: score(e, *weights))
                             for weights in ((0, 0, 0), (5, 0, 6), (5, 32, 6))]
        v, _, h = votes[recent]
        return dict(row=row, recent=recent, past_pulls=paid, support=recent if 2*v >= 3*UNIT else None,
                    strict=recent if v >= 2*UNIT else None, joint=recent if 2*(v+h) >= 5*UNIT else None)


class Probe:
    def __init__(self, source, target, blob, totals):
        self.source, self.target, self.blob, self.totals = source, target, blob, totals
        self.history = History()
        self.pending = None
        self.next = 0

    def predict(self, t, cache, static, past):
        require(t == self.next and self.pending is None, 'incomplete previous window')
        if self.source is None:
            self.pending = {}
        else:
            width, picks, _ = self.source[t]
            self.pending = self.history.predict(picks, set(cache) | {static}, past) if width <= 6 else {}

    def score(self, candidates, planned):
        require(self.pending is not None and planned == pulls(self.blob, len(candidates)), 'missing forecast')
        width, target, _ = self.target[self.next]
        n = len(candidates)
        link = frozenset(candidates[:planned])
        counts = Counter(target)
        cpu = sum(counts[e] for e in candidates[planned:])
        base = cost(self.blob, n)
        avoid = saving(self.blob, n, planned)
        replan = base-cost(self.blob, n-1) if n else 0
        for label in POLICIES:
            x = self.pending.get(label)
            issued, routed, hit = int(x is not None), int(x in candidates), int(x in link)
            r = self.totals[band(width), self.blob, label]
            for i, v in enumerate((1, width, n, planned, cpu, base, issued, routed, hit, hit*avoid, routed*replan)):
                r[i] += v
        if self.source is not None:
            self.history.append(self.source[self.next][1], target, link)
        self.next += 1
        self.pending = None


def replay(trace):
    initial, windows, _ = read_trace(trace.read_bytes(), ordered=True)
    ref = [r for r in reference(LAYERS_CSV) if r['policy'] == 'rank131']
    require([len(h)-1 for h in initial] == [r['slots'] for r in ref], 'starting allocation')
    public = []
    for fold, start, end in FOLDS:
        totals = defaultdict(lambda: [0]*len(FIELDS))
        for i, header in enumerate(initial):
            group = [(w, Counter(p), n) for w, p, n in windows[i][:end]]
            scores = fixed_order(group[:start], group[start:])

            def rank(t, e, f, last=None):
                return scores[t][e] + 512*f

            probe = Probe(windows[i-1][start:end] if i else None, windows[i][start:end], size(i), totals)
            counts = replay_layer(header, group[start:], size(i), 'lfu', 32, True, probe=probe,
                                  retention=rank, promote=rank)
            require(probe.next == end-start and probe.pending is None, 'partial interval')
            if fold == 'held':
                require(counts == tuple(ref[i][k] for k in ('host', 'pulls', 'admissions')), 'control changed')
        for key, row in sorted(totals.items()):
            public.append(dict(zip(KEYS + FIELDS, (fold, *key, *row))))
    return public


def summaries(data):
    for fold, _, _ in FOLDS:
        for label in POLICIES:
            items = [r for r in data if r['fold'] == fold and r['policy'] == label and r['band'] != '7-16']
            total = {k: sum(r[k] for r in items) for k in FIELDS}
            for k in ('pulls', 'issued', 'on_plan', 'routed'):
                total[k+'_bytes'] = sum(r[k]*r['blob'] for r in items)
            yield fold, label, total


def ratios(row):
    def ratio(key, denom):
        return row[key]/max(1, row[denom])
    return (ratio('routed', 'issued'), ratio('on_plan', 'issued'), ratio('on_plan', 'pulls'),
            (row['issued_bytes']-row['on_plan_bytes'])/row['pulls_bytes'],
            ratio('saved_us', 'split_us'), ratio('replan_us', 'split_us'))


def load(path=DATA):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == KEYS+FIELDS, 'public columns')
        return [{k: v if k in ('fold', 'band', 'policy') else int(v) for k, v in r.items()} for r in reader]


def audit(data):
    expected = sorted(product([f for f, _, _ in FOLDS], BANDS, (IQ1, IQ2), POLICIES))
    require([tuple(r[k] for k in KEYS) for r in data] == expected, 'forecast coverage')
    table = dict(zip(expected, data))
    old = {(r['fold'], r['band'], r['blob']): r for r in control()
           if r['policy'] == 'control' and r['mode'] == 'guarded'}
    for (fold, b, blob, label), r in table.items():
        ref = old[fold, b, blob]
        require(all(type(r[k]) is int and r[k] >= 0 for k in FIELDS), 'invalid counter')
        require(all(r[k] == ref[k] for k in BASE), 'different control')
        eligible = r['visits'] * (27 if blob == IQ1 else 12) // (28 if blob == IQ1 else 12)
        require(r['on_plan'] <= r['routed'] <= r['issued'] <= eligible and
                r['on_plan'] <= r['pulls'] and r['routed']-r['on_plan'] <= r['host']-r['pulls'],
                'prediction bounds')
        require(r['saved_us'] <= min(r['split_us'], r['on_plan']*sum(COSTS[blob][2:4])) and
                r['replan_us'] <= min(r['split_us'], r['routed']*max_loss(blob)), 'duration bounds')
        if b == '7-16':
            require(r['issued'] == 0, 'wide prediction')
        if label in ('past_pulls', 'row'):
            require(r['issued'] == table[fold, b, blob, 'recent']['issued'], 'proposal count')
        else:
            parent = table[fold, b, blob, 'support' if label == 'strict' else 'recent']
            for k in FIELDS[len(BASE):]:
                require(r[k] <= parent[k], 'gate is not a subset')
            require(r['issued']-r['on_plan'] <= parent['issued']-parent['on_plan'], 'new waste')
    for _, _, r in summaries(data):
        require(0 < r['pulls_bytes'] and 0 < r['issued'], 'empty evaluation')


def max_loss(blob):
    return max(cost(blob, n)-cost(blob, n-1) for n in range(1, 37))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='optional original private routing capture')
    parser.add_argument('--csv', action='store_true', help='write the public counts')
    args = parser.parse_args()
    public = load()
    audit(public)
    data = replay(args.trace) if args.trace else public
    require(public == data, 'forecast replay drift')
    if args.csv:
        write(data)
        return
    print('Widths 1–6, including the first layer in the denominator')
    print('Interval, rule, guesses, routed, precision, coverage, extra bytes, fixed split saving, replanned saving')
    for fold, method, r in summaries(data):
        print(f"{fold} {method:11} {r['issued']:6}", *(f'{x:7.3%}' for x in ratios(r)))


if __name__ == '__main__':
    main()
