#!/usr/bin/env python3
"""Replay conditional expert prefetch against Rank131 with a single modeled PCIe lane."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, TransferPlan, pulls, read_trace, replay_layer, require
from maya_look220 import DATA as LOOK, History, UNIT, load as original
from maya_overlap192 import GATE_UP
from maya_policy import size
from maya_policy_replay import FOLDS, LAYERS_CSV, fixed_order, load as reference, write
from maya_ring217 import BANDS, band
from maya_value187 import cost

DATA = LOOK.with_name('maya-lead280.csv')
PAGE = 4096
WHOLE = ('always', 'wait400', 'scratch400')
FIXED = ('fixed_matrix', 'fixed_pages')
POLICIES = ('rank131', *WHOLE, *FIXED, 'matrix', 'pages', 'supported')
KEYS = ('fold', 'band', 'blob', 'policy')
FIELDS = (
    'visits',
    'rows',
    'host',
    'pulls',
    'admissions',
    'cpu_picks',
    'split_us',
    'issued',
    'routed',
    'used',
    'early_bytes',
    'wasted_bytes',
    'residual_us',
    'changed_visits',
    'to_cpu',
    'to_gpu',
)


def forecasts(source, target):
    """Only completed pairs can vote. Excluding residents later leaves each vote unchanged."""
    history = History()
    for (width, picks, _), (w, dest, _) in zip(source, target, strict=True):
        require(width == w, 'layer width mismatch')
        yield history.votes(picks, set()) if w <= 6 else {}
        history.append(picks, dest, frozenset())


def prefix(blob, slack, policy):
    """One early submission. Only whole-expert policies may carry debt past routing."""
    require(slack >= 0 and policy in POLICIES, 'invalid lead')
    if policy == 'rank131':
        return 0
    if policy in WHOLE:
        return blob if policy == 'always' or slack >= 400 else 0
    unit, setup = COSTS[blob][2:4]
    available = max(0, slack - setup) * blob // unit
    if available >= blob:
        return blob
    if policy in ('matrix', 'fixed_matrix'):
        return GATE_UP if available >= GATE_UP else (GATE_UP // 2 if available >= GATE_UP // 2 else 0)
    return available // PAGE * PAGE


def predict(votes, cache, static, past, policy):
    def score(e):
        v, r, _ = votes[e]
        return 100 * v + 5 * r + 6 * UNIT * past[e], r, -e

    e = max((x for x in votes if x != static and x not in cache), key=score, default=None)
    if e is not None and policy == 'supported' and votes[e][0] < UNIT:
        return None
    return e


@lru_cache(maxsize=32768)
def price(blob, n, s, used, debt):
    """Return split duration and remaining CPU tail available to the following layer."""
    require(0 <= s <= min(n, 16) and 0 <= used <= min(s, 1) * blob and debt >= 0, 'impossible split')
    cpu, call, unit, request, gpu = COSTS[blob]
    host = call + cpu * (n - s) if n > s else 0
    late = request + unit * s - unit * used // blob if s * blob > used else 0
    link = debt + late
    return max(host, link) + gpu * s, max(0, host - link)


@lru_cache(maxsize=32768)
def choose(blob, n, hit, part, debt):
    """Use a full hit immediately. A partial hit can stay on CPU when pulling more loses."""

    def option(s):
        return price(blob, n, s, part if hit and s else 0, debt)[0], s

    return min(option(j) for j in range(int(hit and part == blob), min(n, 16) + 1))


def schedule(blob, candidates, guess, part, slack, policy):
    n = len(candidates)
    require(
        (guess is None) == (part == 0) and (not part or part == prefix(blob, slack, policy)),
        'invalid speculative transfer',
    )
    unit, setup = COSTS[blob][2:4]
    debt = max(0, setup + (unit * part + blob - 1) // blob - slack) if part else 0
    hit = guess in candidates
    normal = pulls(blob, n)
    order = candidates[:normal]
    if policy in WHOLE or (hit and policy not in FIXED):
        time, s = choose(blob, n, hit, part, debt)
        if policy in WHOLE:
            order = ((guess,) + tuple(e for e in candidates if e != guess))[:s] if hit else candidates[:s]
        elif time < cost(blob, n):
            order = candidates[:s] if guess in candidates[:s] else (*candidates[: s - 1], guess)
    used = guess in order
    elapsed, tail = price(blob, n, len(order), part if used else 0, debt)
    transient = guess if used and policy == 'scratch400' else None
    return TransferPlan(order, transient), elapsed, tail, debt


class Layer:
    def __init__(self, blob, policy, votes, group, slack, control, totals):
        self.blob = blob
        self.policy, self.votes, self.group = policy, votes, group
        self.slack, self.control, self.totals = slack, control, totals
        self.pending = None
        self.t = 0

    def begin(self, t, width, capacity):
        return capacity, ()

    def predict(self, t, cache, static, past):
        require(self.t == t and self.pending is None, 'incomplete visit')
        # No current target picks, rank scores or future cache entries here.
        part = prefix(self.blob, self.slack[t], self.policy)
        guess = predict(self.votes[t], cache, static, past, self.policy) if part else None
        self.pending = guess, (part if guess is not None else 0)

    def plan(self, t, blob, candidates):
        require(self.t == t and blob == self.blob and self.pending is not None, 'missing forecast')
        guess, part = self.pending
        plan, elapsed, self.slack[t], debt = schedule(
            blob, candidates, guess, part, self.slack[t], self.policy
        )
        self.pending = plan, guess, part, elapsed, debt
        return plan

    def score(self, candidates, planned):
        require(self.pending[0].experts == tuple(candidates[:planned]), 'placement mismatch')

    def land(self, t, cache, past, candidates, planned, selected, displaced):
        plan, guess, part, elapsed, debt = self.pending
        width, counts, _ = self.group[t]
        cpu = frozenset(candidates[planned:])
        if self.policy == 'rank131':
            require(elapsed == cost(self.blob, len(candidates)), 'reference cost')
            self.control.append(cpu)
        base = self.control[t]
        if self.policy in FIXED:
            require(cpu == base, 'fixed assignment drift')
        require(plan.transient is None or plan.transient not in selected, 'scratch admission')
        used = guess in plan.experts

        def picks(group):
            return sum(counts[e] for e in group)

        row = self.totals[band(width), self.blob, self.policy]
        values = (
            1,
            width,
            len(candidates),
            planned,
            len(selected),
            picks(cpu),
            elapsed,
            int(bool(part)),
            int(guess in candidates),
            int(used),
            part,
            0 if used else part,
            debt,
            int(cpu != base),
            picks(cpu - base),
            picks(base - cpu),
        )
        for j, v in enumerate(values):
            row[j] += v
        self.pending = None
        self.t += 1


def replay(trace):
    initial, windows, _ = read_trace(trace.read_bytes(), ordered=True)
    ref = [r for r in reference(LAYERS_CSV) if r['policy'] == 'rank131']
    require([len(h) - 1 for h in initial] == [r['slots'] for r in ref], 'starting allocation')
    public = []
    for fold, start, end in FOLDS:
        totals = defaultdict(lambda: [0] * len(FIELDS))
        # One value per window crosses from layer i to i+1. Never borrow time from another window.
        slack = {policy: [0] * (end - start) for policy in POLICIES}
        for i, header in enumerate(initial):
            group = [(w, Counter(p), n) for w, p, n in windows[i][:end]]
            scores = fixed_order(group[:start], group[start:])

            def rank(t, e, f, last=None):
                return scores[t][e] + 512 * f

            votes = (
                list(forecasts(windows[i - 1][start:end], windows[i][start:end]))
                if i
                else [{}] * (end - start)
            )
            control = []
            for policy in POLICIES:
                view = Layer(size(i), policy, votes, group[start:], slack[policy], control, totals)
                counts = replay_layer(
                    header,
                    view.group,
                    size(i),
                    'lfu',
                    32,
                    True,
                    probe=view,
                    layout=view,
                    ordered_planner=view.plan,
                    retention=rank,
                    promote=rank,
                )
                require(view.t == end - start and view.pending is None, 'incomplete interval')
                if fold == 'held' and (policy in FIXED or policy == 'rank131'):
                    require(
                        counts == tuple(ref[i][k] for k in ('host', 'pulls', 'admissions')), 'control changed'
                    )
        for key, row in sorted(totals.items()):
            public.append(dict(zip(KEYS + FIELDS, (fold, *key, *row), strict=True)))
    return public


def summaries(data, bands=BANDS[:2]):
    for fold, _, _ in FOLDS:
        for policy in POLICIES:
            items = [r for r in data if r['fold'] == fold and r['band'] in bands and r['policy'] == policy]
            row = {k: sum(r[k] for r in items) for k in FIELDS}
            row['bytes'] = sum(r['blob'] * r['pulls'] + r['wasted_bytes'] for r in items)
            yield fold, policy, row


def load(path=DATA):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == KEYS + FIELDS, 'public columns')
        return [{k: v if k in ('fold', 'band', 'policy') else int(v) for k, v in r.items()} for r in reader]


def audit(data):
    expected = sorted(product([fold for fold, _, _ in FOLDS], BANDS, (IQ1, IQ2), POLICIES))
    require([tuple(r[k] for k in KEYS) for r in data] == expected, 'missing replay groups')
    cells = dict(zip(expected, data))
    source = {(r['fold'], r['band'], r['blob']): r for r in original() if r['policy'] == 'recent'}
    for (fold, b, blob, policy), r in cells.items():
        base = cells[fold, b, blob, 'rank131']
        ref = source[fold, b, blob]
        require(all(type(r[k]) is int and r[k] >= 0 for k in FIELDS), 'invalid counter')
        require((r['visits'], r['rows']) == (ref['visits'], ref['rows']), 'visit coverage')
        if policy == 'rank131':
            require(
                all(r[k] == ref[k] for k in FIELDS[:7] if k != 'admissions') and not r['issued'],
                'reference drift',
            )
        if policy in FIXED or policy == 'rank131':
            require(
                all(r[k] == base[k] for k in FIELDS[:6])
                and r['split_us'] <= base['split_us']
                and r['changed_visits'] == 0,
                'assignment drift',
            )
        capacity = r['visits'] * (27 if blob == IQ1 else 12) // (28 if blob == IQ1 else 12)
        if policy in FIXED:
            require(
                r['issued'] <= ref['issued']
                and r['routed'] <= ref['routed']
                and r['used'] <= ref['on_plan']
                and base['split_us'] - r['split_us'] <= ref['saved_us'],
                'exceeded perfect overlap',
            )
        require(
            r['admissions'] <= r['pulls'] <= min(16 * r['visits'], r['host'])
            and r['host'] <= 6 * r['rows']
            and r['host'] - r['pulls'] <= r['cpu_picks'] <= 6 * r['rows'] - r['pulls'],
            'impossible placement',
        )
        require(
            r['used'] <= min(r['routed'], r['pulls'])
            and r['routed'] <= r['issued'] <= capacity
            and (b != '7-16' or not r['issued']),
            'prediction bounds',
        )
        require(
            r['cpu_picks'] - base['cpu_picks'] == r['to_cpu'] - r['to_gpu']
            and r['to_cpu'] <= r['cpu_picks']
            and r['to_gpu'] <= base['cpu_picks']
            and r['changed_visits'] <= r['visits']
            and r['changed_visits'] <= r['to_cpu'] + r['to_gpu'] <= 96 * r['changed_visits'],
            'CPU transitions',
        )
        chunks = (
            (r['wasted_bytes'], r['issued'] - r['used']),
            (r['early_bytes'] - r['wasted_bytes'], r['used']),
        )
        for transferred, n in chunks:
            if policy in WHOLE:
                require(transferred == n * blob and r['used'] == r['routed'], 'whole expert')
            elif policy in ('matrix', 'fixed_matrix'):
                require(n * (GATE_UP // 2) <= transferred <= n * blob, 'matrix size')
            else:
                require(n * PAGE <= transferred <= n * blob, 'page size')
        limit = sum(COSTS[blob][2:4]) - (0 if policy == 'always' else 400)
        require(r['residual_us'] <= r['issued'] * (limit if policy in WHOLE else 0), 'link debt')
        if policy == 'scratch400':
            require(r['admissions'] <= r['pulls'] - r['used'], 'scratch counted as resident')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='optional original private routing capture')
    parser.add_argument('--csv', action='store_true', help='write the public counts')
    args = parser.parse_args()
    public = load()
    audit(public)
    if args.trace:
        require(replay(args.trace) == public, 'replay changed')
    if args.csv:
        write(public)
        return
    print('Widths 1–6, modeled split and PCIe changes relative to Rank131')
    print('Interval, rule, guesses, used, changes of device, split, bytes, margin per guess (us)')
    for fold, policy, r in summaries(public):
        if policy == 'rank131':
            base = r
            continue
        margin = (base['split_us'] - r['split_us']) / max(1, r['issued'])
        print(
            f"{fold} {policy:12} {r['issued']:6} {r['used']:6} {r['to_cpu']+r['to_gpu']:6} "
            f"{r['split_us']/base['split_us']-1:+.3%} {r['bytes']/base['bytes']-1:+.3%} {margin:.2f}"
        )


if __name__ == '__main__':
    main()
