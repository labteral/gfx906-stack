#!/usr/bin/env python3
"""Model eviction by the cost of the next miss, with transfer selection unchanged.

Use only the two development intervals. The public histogram has no expert IDs.
The replay keeps all 6 picks per row per layer. Its integer costs express the
plan105 objective under warm RAM and immediate landing, never elapsed time.
"""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import mmap
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, LAYERS, pulls, read_trace, replay_layer, require
from maya_policy import DECAY, HISTORY, STRIDE, ranking, shortlists, size
from maya_policy_replay import BLOCKS_CSV, FOLDS, Work, fixed_order, load, write

TABLE = BLOCKS_CSV.with_name('maya-value187.csv')
POLICIES = ('rank131', 'votes', 'value')
FITS = FOLDS[:2]
BANDS = ('1-6', '7-16')


@lru_cache(None)
def cost(blob, missing):
    cpu, call, pull, request, gpu = COSTS[blob]
    n = pulls(blob, missing)
    host = call + cpu*(missing-n) if n < missing else 0
    link = request + pull*n if n else 0
    return max(host, link) + gpu*n


def loss(blob, misses, counts):
    # For each observed expert, hold the other misses fixed and charge
    # the difference between leaving this expert out and keeping it.
    n = len(misses)
    delta = {i: cost(blob, i+1) - cost(blob, i) for i in (n-1, n) if 0 <= i < len(counts)}
    return {e: delta[n-int(e in misses)] for e in counts}


class Prices:
    """Incremental prices from this arm's own earlier decisions, one layer."""
    def __init__(self):
        self.items = deque(maxlen=HISTORY)
        self.total = self.n = 0

    def append(self, values):
        if len(self.items) == HISTORY:
            old = self.items[0]
            self.n -= len(old)
            self.total -= sum(old.values())
        self.items.append(values)
        self.n += len(values)
        self.total += sum(values.values())

    def correction(self, choices):
        # Normalize by the mean marginal cost in the completed history.
        # Apply the ratio only to successor votes. Keep the LFU prior.
        diff = [0]*384
        for j, weight in choices:
            require(0 <= j < len(self.items)-len(DECAY), 'unfinished successor')
            for offset, factor in enumerate(DECAY, 1):
                scale = weight*factor*256
                for e, value in self.items[j+offset].items():
                    diff[e] += scale*(value*self.n-self.total)
        return max(1, self.total), diff


class Probe(Work):
    def __init__(self, windows, blob, hist, policy, votes, choices):
        super().__init__(windows, blob)
        self.hist, self.policy, self.votes = hist, policy, votes
        self.choices, self.prices = choices, Prices()

    def predict(self, t, cache, static, past):
        if self.policy == 'value':
            # Freeze every score before exposing the current miss set.
            self.scale, self.diff = self.prices.correction(self.choices[t])
        super().predict(t, cache, static, past)

    def retain(self, t, expert, freq, last):
        return self.votes(t, expert, freq)*self.scale + self.diff[expert]

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width, counts, _ = self.windows[self.t]
        if self.policy == 'value':
            self.prices.append(loss(self.blob, self.misses, counts))
        label = self.policy, BANDS[int(width > 6)], self.blob, len(candidates)
        row = self.hist[label]
        row['visits'] += 1
        row['layer_rows'] += width
        row['cpu_picks'] += sum(counts[e] for e in candidates[planned:])


def replay(headers, windows):
    rows = []
    for name, lo, hi in FITS:
        test = [layer[lo:hi] for layer in windows]
        lists = list(shortlists(test))
        hist = defaultdict(Counter)
        for layer, header in enumerate(headers):
            group = test[layer]
            blob = size(layer)
            choices = [row[layer//STRIDE] for row in lists]
            votes = ranking(group, choices)
            fixed = fixed_order(windows[layer][:lo], group)

            def control(t, e, f, last=None):
                return fixed[t][e] + 512*f

            for policy in POLICIES:
                probe = Probe(group, blob, hist, policy, votes, choices)
                transfer = control if policy == 'rank131' else votes
                victim = probe.retain if policy == 'value' else transfer
                h, p, a = replay_layer(header, group, blob, 'lfu', 32, True, probe=probe,
                                       retention=victim, promote=transfer)
                require(a <= p <= h, 'bad placements')
        for (policy, widths, blob, misses), v in sorted(hist.items()):
            rows.append(dict(fold=name, policy=policy, widths=widths, blob=blob,
                             misses=misses, **v))
    return rows


def totals(rows):
    out = Counter()
    for r in rows:
        n, m, b = r['visits'], r['misses'], r['blob']
        out['layer_rows'] += r['layer_rows']
        out['host'] += m*n
        out['pulls'] += pulls(b, m)*n
        out['planned_bytes'] += pulls(b, m)*n*b
        out['cpu_picks'] += r['cpu_picks']
        out['split_us'] += cost(b, m)*n
    return out


def check(rows):
    # Cross-check both controls by interval, width and format.
    known = {(r['fold'], r['policy'], r['widths'], r['blob']): r for r in load(BLOCKS_CSV)
             if r['policy'] in POLICIES[:2] and r['fold'] in {f[0] for f in FITS}}
    keys, groups = set(), defaultdict(list)
    for r in rows:
        key = r['fold'], r['policy'], r['widths'], r['blob']
        m, n = r['misses'], r['visits']
        group = (*key, m)
        lo, hi = (1, 6) if r['widths'] == BANDS[0] else (7, 16)
        p = pulls(r['blob'], m) if 0 <= m <= 6*hi and r['blob'] in COSTS else -1
        require(group not in keys and n > 0 and lo*n <= r['layer_rows'] <= hi*n, 'histogram')
        require(0 <= p <= m and n*m <= 6*r['layer_rows'] and
                n*(m-p) <= r['cpu_picks'] <= 6*r['layer_rows']-n*p, 'assignments')
        keys.add(group)
        groups[key].append(r)
    require(set(groups) == {(name,p,w,b) for name,_,_ in FITS for p in POLICIES
                            for w in BANDS for b in (IQ1, IQ2)}, 'missing group')
    for (name, policy, w, b), items in groups.items():
        ref = known[name, 'votes', w, b]
        layers = sum(size(i) == b for i in range(LAYERS))
        sums = totals(items)
        require(sums['layer_rows'] == layers*ref['rows'], 'row census')
        if policy != 'value':
            ref = known[name, policy, w, b]
            require(all(ref[k] == sums[k] for k in ('host', 'pulls', 'cpu_picks')), 'control drift')
        else:
            require(sum(r['visits'] for r in items) ==
                    sum(r['visits'] for r in groups[name, 'votes', w, b]), 'visit drift')
    for name, lo, hi in FITS:
        for policy in POLICIES:
            require(sum(r['visits'] for r in rows if r['fold'] == name and r['policy'] == policy)
                    == (hi-lo)*LAYERS, 'visit census')


def test_prices():
    # Equal prices must leave the entire voting score in the same order.
    history = Prices()
    for i in range(HISTORY+1):
        history.append({i % 384: 201 if not i else 200})
    scale, correction = history.correction([(0, 1), (HISTORY-4, 33)])
    require(scale == HISTORY*200 and not any(correction), 'rolling history drift')
    try:
        history.correction([(HISTORY-3, 1)])
    except ValueError:
        pass
    else:
        raise ValueError('unfinished match accepted')
    for b in COSTS:
        for n in range(97):
            counts = dict.fromkeys(range(96), 1)
            misses = set(range(n))
            delta = loss(b, misses, counts)
            for e in counts:
                # Direct counterfactual, allowing the split count to change.
                expected = cost(b, len(misses | {e})) - cost(b, len(misses - {e}))
                require(delta[e] == expected > 0, 'incorrect marginal cost')


def report(rows):
    for name, _, _ in FITS:
        for band in (*BANDS, 'all'):
            cells = {p: totals(r for r in rows if r['fold'] == name and r['policy'] == p and
                               (band == 'all' or r['widths'] == band)) for p in POLICIES}
            for p, v in cells.items():
                print(name, band, p, v['layer_rows']//LAYERS, v['split_us'], v['planned_bytes'], v['cpu_picks'])
            if band == 'all':
                v = cells['value']
                passed = all(v['split_us'] < c['split_us'] and v['planned_bytes'] <= c['planned_bytes']
                             and v['cpu_picks'] <= c['cpu_picks'] for c in (cells['votes'], cells['rank131']))
                print(name, 'passed' if passed else 'rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--csv', action='store_true')
    args = parser.parse_args()
    test_prices()
    if args.trace:
        with args.trace.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            headers, windows, _ = read_trace(data, development=True)
        rows = replay(headers, windows)
    else:
        rows = load(TABLE)
    check(rows)
    if args.csv:
        write(rows)
    else:
        if args.trace:
            require(rows == load(TABLE), 'replay changed')
        report(rows)


if __name__ == '__main__':
    main()
