#!/usr/bin/env python3
"""Screen five causal voting changes on two development intervals only."""
import argparse
from collections import Counter, deque
from functools import partial
from heapq import nlargest
from itertools import repeat
import mmap
from pathlib import Path

from maya_cache_replay import IQ1, IQ2, read_trace, require
from maya_context198 import METRICS, TABLE as CONTROL, replay_policy, totals
from maya_policy import DECAY, HISTORY, NEIGHBORS, SCALE, STRIDE, mask, ranking, shortlists, signals
from maya_policy_replay import FOLDS, load, write

TABLE = CONTROL.with_name('maya-match329.csv')
DEV = FOLDS[:2]
MATCH = ('chance', 'rarity', 'recency')
VOTE = ('per_row', 'first')
POLICIES = ('votes', *MATCH, *VOTE)
EXPERTS = 384


def adjusted(a, b, overlap):
    """Remove expected overlap of independent uniform sets of sizes a and b."""
    return 2*SCALE*max(0, EXPERTS*overlap-a*b) // (EXPERTS*(a+b)-2*a*b)


def matches(layers, policy):
    require(policy in ('votes', *MATCH), 'unknown matcher')
    sampled = layers[::STRIDE]
    rings = [deque(maxlen=HISTORY) for _ in sampled]
    for current in zip(*sampled, strict=True):
        prior = None
        lists = []
        for ring, (_, counts, _) in zip(rings, current, strict=True):
            query, n = mask(counts), len(counts)
            rare = 0
            if policy == 'rarity':
                freq = Counter(e for _, _, ids in list(ring)[-32:] for e in ids)
                rare = ~mask(e for e, uses in freq.items() if uses >= 8)
            eligible = len(ring)-len(DECAY)
            scores, candidates = [], []
            for j, (bits, k, _) in enumerate(ring):
                if j >= eligible:
                    break
                common = query & bits
                if policy == 'chance':
                    score = adjusted(n, k, common.bit_count())
                else:
                    overlap = common.bit_count() + (common & rare).bit_count()
                    count = n + k + (query & rare).bit_count() + (bits & rare).bit_count()
                    score = 2*SCALE*overlap // count
                if prior is not None:
                    score = (3*prior[j]+score)//4
                # Discount only for selection. Earlier sampled layers pass
                # their similarity unchanged to the next sampled layer.
                scores.append(score)
                if policy == 'recency':
                    score = score*HISTORY // (HISTORY+eligible-1-j)
                if score:
                    candidates.append((score, j))
            prior = scores
            lists.append(tuple((j, s**4) for s, j in nlargest(NEIGHBORS, candidates)))
            ring.append((query, n, tuple(counts)))
        yield lists


def vote_rank(group, choices, *, policy):
    require(policy in VOTE, 'unknown voting rule')
    past = deque(maxlen=HISTORY)
    # Reuse the original one- and four-window frequencies without successor votes.
    base = signals(group, repeat((), len(group)))
    table = []
    for (width, counts, _), best, (freq, _) in zip(group, choices, base, strict=True):
        votes, total = [0]*EXPERTS, 0
        for j, weight in best:
            require(0 <= j < len(past)-len(DECAY), 'unfinished successor')
            seen = set()
            for offset, factor in enumerate(DECAY, 1):
                rows, ids = past[j+offset]
                value = weight*factor
                if policy == 'per_row':
                    value //= rows
                total += value
                for e in ids:
                    if e not in seen:
                        votes[e] += 256*value
                if policy == 'first':
                    seen.update(ids)
        unit = max(1, total)
        table.append((votes, unit, freq))
        past.append((width, tuple(counts)))

    def rank(t, e, f, last=None):
        votes, unit, recent = table[t]
        return votes[e] + unit*(recent[e]+f)

    return rank


def replay(headers, layers):
    for fold, lo, hi in DEV:
        groups = [layer[lo:hi] for layer in layers]
        original = list(shortlists(groups))
        for policy in POLICIES:
            lists = list(matches(groups, policy)) if policy in MATCH else original
            ranker = partial(vote_rank, policy=policy) if policy in VOTE else ranking
            counts = replay_policy(headers, groups, lists, ranker)
            for (block, band), result in sorted(counts.items()):
                yield dict(fold=fold, block=block, widths=band, policy=policy, **result)


def changes(rows, fold, policy):
    def summary(mode):
        return totals([r for r in rows if r['fold'] == fold and r['policy'] == mode])
    a, b = summary('votes'), summary(policy)
    return {k: b[k]-a[k] for k in METRICS}


def passes(delta):
    return delta['planned_bytes'] < 0 and delta['split_us'] < 0 and delta['cpu_picks'] <= 0


def check(rows):
    expected = [(fold, 0, band, mode) for fold, _, _ in DEV
                for mode in POLICIES for band in ('1-6', '7-16')]
    require([(r['fold'], r['block'], r['widths'], r['policy']) for r in rows] == expected,
            'development inventory')
    ref = {(r['fold'], r['widths']): r for r in load(CONTROL) if r['policy'] == 'votes'}
    for r in rows:
        a = ref[r['fold'], r['widths']]
        require(tuple(r) == tuple(a) and all(type(r[k]) is int and r[k] >= 0 for k in METRICS),
                'invalid counts')
        if r['policy'] == 'votes':
            require(r == a, 'voting baseline')
        n, h, p, size, c, us = (r[k] for k in METRICS)
        require(n == a['layer_rows'] and 0 < p <= h <= 6*n and h-p <= c <= 6*n-p,
                'assignment count')
        require(IQ1*p <= size <= IQ2*p and (size-IQ1*p) % (IQ2-IQ1) == 0 and us > 0,
                'work accounting')
    for policy in POLICIES[1:]:
        require(not all(passes(changes(rows, fold, policy)) for fold, _, _ in DEV),
                'development decision changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='replay the development prefix and print aggregate CSV')
    args = parser.parse_args()
    if args.trace:
        with args.trace.open('rb') as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
            headers, layers, _ = read_trace(data, development=True)
        rows = list(replay(headers, layers))
        check(rows)
        return write(rows)
    check(load(TABLE))
    print('PASS  five voting changes screened on two development intervals, none advanced')


if __name__ == '__main__':
    main()
