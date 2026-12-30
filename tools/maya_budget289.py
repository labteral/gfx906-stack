#!/usr/bin/env python3
"""Limit speculative expert traffic without changing the picks, split or cache."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_balance229 as census
import maya_lead280 as lead
from maya_cache_replay import COSTS, IQ1, IQ2, pulls, replay_layer, require
from maya_policy_replay import FOLDS, fixed_order, write

DATA = lead.DATA.with_name('maya-budget289.csv')
BANDS = lead.BANDS[:2]
POLICIES = ('fixed_pages', 'cap256', 'vote256', 'vote1pct', 'adaptive', 'adaptive1pct', 'oracle')
KEYS = ('fold', 'band', 'blob', 'policy')
FIELDS = ('visits', 'rows', 'host', 'pulls', 'queries', 'issued', 'routed', 'used', 'critical',
          'early_bytes', 'wasted_bytes', 'split_us')
TICKS = (64, 128, 192, 256, 320)


@lru_cache(None)
def levels(blob):
    # Sized by transfer time alone. The prefix from lead280 also pays request setup.
    return tuple(t * blob // COSTS[blob][2] // lead.PAGE * lead.PAGE for t in TICKS)


class History:
    """Five support buckets for one transition and width band. Only past labels."""
    def __init__(self, blob):
        self.blob = blob
        self.credit = 0  # one unit is one hundredth of a byte
        self.stats = [[0] * (2 + len(TICKS)) for _ in range(5)]

    def choose(self, policy, limit, votes):
        if not limit or not votes:
            return 0
        if policy == 'fixed_pages':
            return limit
        sizes = levels(self.blob)
        if policy.endswith('1pct'):
            limit = min(limit, self.credit // (100 * lead.PAGE) * lead.PAGE)
        if policy == 'cap256' or policy.startswith('vote'):
            return min(limit, sizes[3]) if policy == 'cap256' or votes >= lead.UNIT else 0
        require(policy in ('adaptive', 'adaptive1pct'), 'unknown rule')
        n, misses, *saved = self.stats[min(4, 2 * votes // lead.UNIT)]
        if n < 6:
            return 0
        # Hypothetical 5 us per call plus 10% of the unused link time.
        # Compare integer numerators, prefer less traffic at equal value.
        best = choice = 0
        for size, gain in zip(sizes, saved, strict=True):
            if size > limit:
                break
            value = (gain - 5 * n) * 10 * self.blob - misses * COSTS[self.blob][2] * size
            if value > best:
                best, choice = value, size
        return choice

    def settle(self, policy, votes, hit, part, n, s):
        if policy.endswith('1pct'):
            require(100 * part <= self.credit, 'spent future bandwidth')
            self.credit = min(100 * self.blob, self.credit - (0 if hit else 100 * part) + s * self.blob)
        if votes and policy.startswith('adaptive'):
            bucket = self.stats[min(4, 2 * votes // lead.UNIT)]
            bucket[0] += 1
            bucket[1] += int(not hit)
            if hit:
                # The ordinary plan labels even a proposal we declined to send.
                base = lead.price(self.blob, n, s, 0, 0)[0]
                for i, size in enumerate(levels(self.blob), 2):
                    bucket[i] += base - lead.price(self.blob, n, s, size, 0)[0]


class Layer:
    def __init__(self, source, dest, blob, slack, totals):
        self.source, self.dest, self.blob = source, dest, blob
        self.slack, self.totals = slack, totals
        self.predictor = lead.History()
        self.tables = defaultdict(lambda: History(blob))
        self.step = 0
        self.pending = None

    def predict(self, t, cache, static, past):
        require(t == self.step and self.pending is None, 'incomplete visit')
        # Layer zero has no source or incoming slack. Only the width is known.
        w, src, _ = self.source[t] if self.source else (self.dest[t][0], (), 0)
        if w > 6:
            self.pending = (w, src, None, {})
            return
        limits = {p: lead.prefix(self.blob, times[t], 'fixed_pages') for p, times in self.slack.items()}
        require(bool(src) or not any(limits.values()), 'slack across windows')
        votes = self.predictor.votes(src, set()) if limits['fixed_pages'] else {}
        e = lead.predict(votes, cache, static, past, 'fixed_pages')
        proposals = {}
        for p, limit in limits.items():
            if p == 'oracle':
                continue
            require(limit <= limits['fixed_pages'], 'more slack than unrestricted prediction')
            support = votes[e][0] if limit and e is not None else 0
            part = self.tables[lead.band(w), p].choose(p, limit, support)
            require(0 <= part <= limit and (part == self.blob or part % lead.PAGE == 0), 'invalid prefix')
            proposals[p] = (int(bool(limit)), support, part)
        self.pending = (w, src, e, proposals)

    def score(self, candidates, planned):
        t = self.step
        w, src, guess, proposals = self.pending
        width, dest, _ = self.dest[t]
        require(w == width and planned == pulls(self.blob, len(candidates)), 'assignment drift')
        if self.source:
            self.predictor.append(src, dest, frozenset())
        if w <= 6:
            self.account(t, w, guess, proposals, candidates, planned)
        self.step += 1
        self.pending = None

    def account(self, t, w, guess, proposals, candidates, s):
        n = len(candidates)
        b = self.blob
        base = lead.price(b, n, s, 0, 0)[0]
        on_plan = guess in candidates[:s]
        # Only the unattainable bound can see the plan before deciding.
        best = lead.prefix(b, self.slack['oracle'][t], 'fixed_pages') if s else 0
        proposals['oracle'] = (0, 0, best)
        for p, (query, support, part) in proposals.items():
            hit = p == 'oracle' or on_plan
            used = bool(part) and hit
            elapsed, tail = lead.price(b, n, s, part if used else 0, 0)
            self.slack[p][t] = tail
            band = lead.band(w)
            self.tables[band, p].settle(p, support, hit, part, n, s)
            values = (1, w, n, s, query, int(bool(part)), int(bool(part) and (hit or guess in candidates)),
                      int(used), int(elapsed < base), part, 0 if used else part, elapsed)
            row = self.totals[band, b, p]
            for i, v in enumerate(values):
                row[i] += v
        require(self.slack['fixed_pages'][t] <= self.slack['oracle'][t], 'impossible tail')


def replay(trace):
    initial, windows, _ = lead.read_trace(trace.read_bytes(), ordered=True)
    data = []
    for fold, start, end in FOLDS:
        totals = defaultdict(lambda: [0] * len(FIELDS))
        slack = {p: [0] * (end - start) for p in POLICIES}
        for i, header in enumerate(initial):
            group = [(w, Counter(p), n) for w, p, n in windows[i][:end]]
            scores = fixed_order(group[:start], group[start:])

            def rank(t, e, f, last=None):
                return scores[t][e] + 512 * f

            src = windows[i-1][start:end] if i else None
            probe = Layer(src, windows[i][start:end], lead.size(i), slack, totals)
            replay_layer(header, group[start:], probe.blob, 'lfu', 32, True,
                         probe=probe, retention=rank, promote=rank)
            require(probe.step == end - start and probe.pending is None, 'unscored visit')
        for key, counts in sorted(totals.items()):
            data.append(dict(zip(KEYS + FIELDS, (fold, *key, *counts), strict=True)))
    return data


def reference():
    totals = defaultdict(Counter)
    for r in census.load():
        if r['policy'] != 'control' or r['band'] not in BANDS:
            continue
        b, n, visits = r['blob'], r['misses'], r['visits']
        s = pulls(b, n)
        host, link, tail = census.parts('control', b, n, s)
        lower = (host + tail) // census.UNIT
        base = (max(host, link) + tail) // census.UNIT
        totals[r['fold'], r['band'], b].update(visits=visits, rows=r['rows'], pulls=s*visits,
            host=n*visits, base_us=base*visits, floor_us=lower*visits, link_bound=visits*int(link>host))
    return totals


def load(path=DATA):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == KEYS + FIELDS, 'public columns')
        return [{k: v if k in ('fold', 'band', 'policy') else int(v) for k, v in r.items()} for r in reader]


def audit(data):
    keys = sorted(product([fold for fold, _, _ in FOLDS], BANDS, (IQ1, IQ2), POLICIES))
    require([tuple(r[k] for k in KEYS) for r in data] == keys, 'missing budget groups')
    cells = dict(zip(keys, data, strict=True))
    fixed = {(r['fold'], r['band'], r['blob']): r for r in lead.load() if r['policy'] == 'fixed_pages'}
    refs = reference()
    for (fold, band, b, p), row in cells.items():
        key = fold, band, b
        ref = refs[key]
        require(all(type(row[k]) is int and row[k] >= 0 for k in FIELDS), 'invalid counter')
        require(all(row[k] == ref[k] for k in FIELDS[:4]), 'placement changed')
        if p == 'fixed_pages':
            require(all(row[k] == fixed[key][k] for k in FIELDS if k in fixed[key]), 'fixed replay drift')
        if p == 'oracle':
            require(row['queries'] == row['wasted_bytes'] == 0 and row['used'] == row['issued'], 'oracle missed')
        else:
            require(row['issued'] <= row['queries'] <= cells[(*key, 'fixed_pages')]['queries']
                    and row['issued'] <= fixed[key]['issued'] and row['used'] <= fixed[key]['used']
                    and fixed[key]['split_us'] <= row['split_us']
                    and row['wasted_bytes'] <= fixed[key]['wasted_bytes'], 'unrestricted prediction exceeded')
        require(ref['floor_us'] <= cells[(*key, 'oracle')]['split_us'] <= row['split_us'] <= ref['base_us'],
                'critical path bound')
        require(row['critical'] <= min(ref['link_bound'], row['used'], ref['base_us'] - row['split_us'])
                and row['used'] <= min(row['routed'], row['pulls'])
                and row['routed'] <= row['issued'] <= row['visits'], 'incorrect hit counts')
        if p.endswith('1pct'):
            require(100 * row['wasted_bytes'] <= b * row['pulls'], 'traffic budget exceeded')
        for count, size in ((row['issued'] - row['used'], row['wasted_bytes']),
                            (row['used'], row['early_bytes'] - row['wasted_bytes'])):
            cap = levels(b)[3] if p.startswith(('vote', 'cap')) else levels(b)[-1] if p.startswith('adaptive') else b
            require(count * lead.PAGE <= size <= count * cap, 'prefix out of range')
            if cap < b:
                require(size % lead.PAGE == 0, 'unaligned prefix')


def summaries(data):
    refs = reference()
    for fold, _, _ in FOLDS:
        ref = sum((refs[fold, band, b] for band in BANDS for b in (IQ1, IQ2)), Counter())
        for p in POLICIES:
            group = [r for r in data if r['fold'] == fold and r['policy'] == p]
            total = {k: sum(r[k] for r in group) for k in FIELDS}
            saved = ref['base_us'] - total['split_us']
            normal = sum(r['blob'] * r['pulls'] for r in group)
            # Sensitivity only. No timing from another processor is a measured Xeon cost.
            def net(us):
                if p == 'oracle':
                    return ''
                value = saved - 2*total['queries'] - us*total['issued']
                return f"{100*value/ref['base_us']:.4f}"

            yield dict(fold=fold, policy=p, **total, planned_bytes=normal, **{k: ref[k] for k in
                ('base_us', 'floor_us', 'link_bound')}, saved_us=saved,
                saving_pct=f"{100*saved/ref['base_us']:.4f}",
                extra_pct=f"{100*total['wasted_bytes']/normal:.4f}",
                net_2_5_pct=net(5), net_2_15_pct=net(15))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--csv', action='store_true', help='print counters by width and format')
    args = parser.parse_args()
    data = replay(args.trace) if args.trace else load()
    audit(data)
    write(data if args.csv else list(summaries(data)))


if __name__ == '__main__':
    main()
