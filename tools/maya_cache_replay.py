#!/usr/bin/env python3
"""Replay Maya XS trunk routes with the fixed planner and a fixed VRAM budget.

    python3 tools/maya_cache_replay.py PRIVATE_TRACE > docs/data/maya-cache-replay.csv
    python3 tools/maya_cache_replay.py   # check and reprint the aggregate CSV

The private DS4_ROUTE_TRACE capture mixes prompt and decode work. Count a row
once across all 40 layers. Exclude drafter records. Each distinct nonresident
expert in a layer-window costs one logical host blob, including those pulled
over PCIe. PCIe is a subset of host bytes. Neither counts rereads, protocol
overheads, startup, background swaps, synchronization or actual elapsed time.
Replay fixes routing and assumes all host weights are warm and streamable.
Changes to the split can change numerics and subsequent routes in a live run.

The control uses recorded pre-split residency flags with plan105 costs, not
the historical adaptive split. For both replacement policies ignore those
flags entirely. The header counts occupied slots, already excluding one swap
spare per layer. Keep one static resident per layer (lowest initial index as
a deterministic proxy, since profile rank is absent). Control slot classes
are unknown and left blank in the table. Start the remaining
807 - 40 = 767 slots empty. No borrowing between layers, background fills or
extra transfers. RAM keeps a copy of every replaceable expert. A landing is
available next window and cannot evict anything in use this window.

Recent frequency counts distinct windows of use in the preceding eight
layer visits, as in experiment 87. Include hits and misses, never future
routes. Also test a longer history for sensitivity. LFU evicts by frequency,
then recency. Equal timestamps break by index. The optional transfer tie
break prefers recent frequency only within equal current multiplicities.
It never changes the planner's count for a given miss set.

Input checks cover framing, geometry, row uniqueness, flag consistency,
layer order and the archived aggregate census. The public CSV retains counts
by down-projection format (IQ1_S or IQ2_XXS) so anyone can verify the byte
arithmetic without the private input. Landings count successful admissions.
Only a fresh replay can verify the individual routing and cache decisions.
"""
import argparse
import csv
import struct
import sys
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

DATA = Path(__file__).resolve().parents[1] / 'docs/data/maya-cache-replay.csv'
LAYERS = 40
RESIDENT_SLOTS = 807
ROWS = 14_897
MISSES = 1_589_917
# Trunk format map checked across all four experiment 81 pull-plan captures.
MIXED = {2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15}
IQ1, IQ2 = 6_912_000, 7_649_280
# Integer microseconds from maya-plan105.patch: CPU, call, pull, request, GPU.
COSTS = {IQ1: (265, 133, 606, 28, 19), IQ2: (305, 132, 652, 27, 18)}
POLICIES = [('observed', 0, False), ('lru', 0, False), ('lru', 8, True),
            ('lfu', 8, False), ('lfu', 8, True), ('lfu', 32, False), ('lfu', 32, True),
            ('lfu', 64, True), ('lfu', 128, True),
            ('filtered', 8, True), ('filtered', 32, True), ('filtered', 64, True)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(None)
def pulls(blob, misses):
    """Warm split_time / lane_take_win. Ties keep the smaller transfer count."""
    cpu, call, pull, request, gpu = COSTS[blob]

    def cost(s):
        host = call + cpu * (misses - s) if s < misses else 0
        link = request + pull * s if s else 0
        return max(host, link) + gpu * s

    return min(range(min(misses, 16) + 1), key=cost)


def read_trace(data, *, ordered=False, development=False, draft_observer=None):
    """Optionally preserve row order or observe draft routes before each trunk window."""
    pos = 0

    def take(n):
        nonlocal pos
        require(pos + 4*n <= len(data), 'truncated integer record')
        values = struct.unpack_from(f'<{n}i', data, pos)
        pos += 4*n
        return values

    headers = []
    for layer in range(LAYERS):
        tag, index, slots = take(3)
        require((tag, index) == (80, layer) and 2 <= slots < 384, 'resident header')
        initial = take(slots)
        require(tuple(sorted(set(initial))) == initial and 0 <= initial[0] <= initial[-1] < 384,
                'invalid initial placement')
        headers.append(initial)
    require(sum(map(len, headers)) == RESIDENT_SLOTS, 'unexpected slot budget')

    windows = [[] for _ in headers]
    records = draft = rows = unique = cold = 0
    while pos < len(data):
        tag, layer, width, k = take(4)
        require(tag == 82 and 0 <= layer < 43 and 1 <= width <= 16, 'route header')
        trunk = layer < LAYERS
        require(k == (6 if trunk else 3), 'unexpected top-k')
        n = width * k
        picks = take(n)
        flags = data[pos:pos+n]
        pos += n
        require(len(flags) == n and max(flags) <= 1, 'invalid residency flags')
        require(0 <= min(picks) and max(picks) < (384 if trunk else 128), 'invalid pick')
        require(all(len(set(picks[j:j+k])) == k for j in range(0, n, k)), 'duplicate row pick')
        if not trunk:
            require(layer == 40 + draft % 3, 'incomplete draft window')
            if draft_observer is not None:
                require(records % LAYERS == 0, 'draft interleaved inside a trunk window')
                draft_observer.visit(layer, width, picks)
            draft += 1
            continue
        require(layer == records % LAYERS, 'incomplete trunk window')
        if layer == 0:
            if draft_observer is not None:
                draft_observer.start()
            window_width = width
            rows += width
        require(width == window_width, 'inconsistent trunk width')
        counts = Counter(picks)
        resident = dict(zip(picks, flags))
        require(all(resident[e] == f for e, f in zip(picks, flags)), 'inconsistent residency')
        misses = len(counts) - sum(resident.values())
        windows[layer].append((width, picks if ordered else counts, misses))
        records += 1
        unique += len(counts)
        cold += misses
        if development and records == 1815 * LAYERS:
            require((rows, unique) == (8642, 1320992), 'unexpected development census')
            return headers, windows, rows

    require(not development, 'short development archive')
    require((records, draft, rows, unique, cold) == (145200, 9783, ROWS, 2398631, MISSES),
            'unexpected archive census')
    return headers, windows, rows


class TransferPlan(NamedTuple):
    """Explicit warm transfers in admission order, with at most one scratch-only expert."""
    experts: tuple
    transient: Optional[int] = None


def replay_layer(initial, windows, blob, policy, history, tie, capacity=None, probe=None, retention=None, promote=None,
                 margin=None, layout=None, planner=None, ordered_planner=None, cpu_only=frozenset()):
    require(planner is None or ordered_planner is None, 'multiple warm planners')
    require((planner is None and ordered_planner is None) or policy != 'observed',
            'observed misses cannot replay alternative cache histories')
    static = initial[0]
    if cpu_only:
        require(ordered_planner is not None and static not in cpu_only and
                all(type(e) is int and 0<=e<384 for e in cpu_only),'invalid CPU-only selection')
    if capacity is None:
        capacity = len(initial) - 1
    require(0 < capacity < 384, "invalid dynamic capacity")
    cache = {}  # expert -> last layer visit
    past = [0] * 384
    recent = deque()
    host = stream = landed = 0
    for step, (width, counts, observed) in enumerate(windows):
        if policy == 'observed':
            host += observed
            stream += pulls(blob, observed)
            continue

        # A temporary slot can disappear between windows. Its backing RAM copy remains valid.
        budget = capacity
        if layout is not None:
            budget, retired = layout.begin(step, width, capacity)
            for expert in retired:
                del cache[expert]
            require(len(cache) <= budget < 384, 'invalid temporary slot budget')
        # Score before exposing this window's target picks to the predictor.
        if probe is not None:
            probe.predict(step, cache.keys(), static, past)
        candidates = []
        for e in counts:
            if e in cache:
                cache[e] = step
            elif e != static:
                candidates.append(e)
        host += len(candidates)
        # The single-row split uses the first warm picks in router order.
        # Windows use decreasing multiplicity then increasing expert index.
        if promote is not None:
            require(policy == 'lfu' and tie, 'promotion requires LFU placement')
            # Keep current multiplicity first and preserve original tie order.
            candidates.sort(key=lambda e: (-counts[e], -promote(step, e, past[e]), 0 if width == 1 else e))
        elif width == 1:
            if tie:
                candidates.sort(key=lambda e: -past[e])  # stable
        else:
            candidates.sort(key=lambda e: (-counts[e], -past[e] if tie else 0, e))

        if cpu_only:
            # Stable partition after ranking. The planner still sees all
            # misses, but can transfer only the leading unreserved ones.
            candidates.sort(key=cpu_only.__contains__)
        transient = None
        if ordered_planner is not None:
            planned = ordered_planner(step, blob, tuple(candidates))
            if isinstance(planned, TransferPlan):
                front, transient = planned
                require(policy == 'lfu' and margin is None and type(front) is tuple and
                        all(type(e) is int and e in candidates for e in front) and len(set(front)) == len(front),
                        'invalid transfer order')
                require(transient is None or (type(transient) is int and transient in front),
                        'scratch expert was not transferred')
                candidates = list(front) + [e for e in candidates if e not in front]
                planned = len(front)
        elif planner is not None:
            planned = planner(blob, len(candidates))
        else:
            planned = pulls(blob, len(candidates))
        require(type(planned) is int and 0 <= planned <= min(len(candidates), 16), 'invalid warm split')
        if cpu_only:
            require(not cpu_only.intersection(candidates[:planned]),'CPU-only expert transferred')
        stream += planned
        if probe is not None:
            probe.score(candidates, planned)
        # Fix the victim list before admission. Hits and new landings are protected.
        victims = [e for e in cache if cache[e] < step]
        if retention is not None:
            # The ordering and number of planned transfers are already fixed.
            require(policy == 'lfu', 'retention requires LFU placement')
            victims.sort(key=lambda e: (retention(step, e, past[e], cache[e]), cache[e], e))
        elif policy in ('lfu', 'filtered'):
            victims.sort(key=lambda e: (past[e], cache[e], e))
        else:
            victims.sort(key=lambda e: (cache[e], e))
        free = budget - len(cache)
        accepted = min(planned, free + len(victims))
        selected = candidates[:accepted]
        if transient is not None:
            selected = [e for e in candidates[:planned] if e != transient][:accepted]
            accepted = len(selected)
        if margin is not None:
            require(policy == 'lfu' and retention is not None, 'rank required')
            # Reject the landing only. The pull still uses its staging buffer.
            # A rejected expert leaves the same victim available to the next.
            admitted = []
            for e in candidates[:planned]:
                i = len(admitted) - free
                if i >= len(victims):
                    break
                if i >= 0:
                    old = victims[i]
                    if retention(step, e, past[e], step) + margin < retention(step, old, past[old], cache[old]):
                        continue
                admitted.append(e)
            selected, accepted = admitted, len(admitted)
        if policy == 'filtered':
            # Only reorder the already planned transfers for admission.
            # Keep incumbents with strictly higher historical frequency.
            selected.sort(key=lambda e: -past[e])
            for i in range(free, accepted):
                if past[selected[i]] < past[victims[i - free]]:
                    selected = selected[:i]
                    accepted = i
                    break
        displaced = victims[:max(0, accepted - free)]
        if layout is not None:
            layout.land(step, cache.keys(), past, candidates, planned, selected, displaced)
        for e in displaced:
            del cache[e]
        for e in selected:
            cache[e] = step
        landed += accepted
        require(len(cache) <= budget and static not in cache, 'cache budget exceeded')

        if history:
            recent.append(counts)
            for e in counts:
                past[e] += 1
            if len(recent) > history:
                for e in recent.popleft():
                    past[e] -= 1
    return host, stream, landed


def aggregate(config, rows, h1, h2, p1, p2, landed):
    policy, history, tie = config
    require(rows == ROWS and 0 <= p1 <= h1 and 0 <= p2 <= h2 and
            0 <= landed <= p1 + p2, 'invalid traffic counts')
    if policy == 'observed':
        require(h1 + h2 == MISSES and landed == 0, 'control counts')

    def mb(a, b):
        return f'{(a*IQ1 + b*IQ2) / (rows*1_000_000):.2f}'

    return dict(planner='plan105', policy=policy, history_windows=history,
                transfer_tie='frequency' if tie else 'default', rows=rows,
                resident_slots=RESIDENT_SLOTS, spare_slots=LAYERS,
                static_slots='' if policy == 'observed' else LAYERS,
                recent_slots='' if policy == 'observed' else RESIDENT_SLOTS - LAYERS,
                host_iq1=h1, host_iq2=h2, pcie_iq1=p1, pcie_iq2=p2,
                landings=landed, host_MB_per_row=mb(h1, h2), pcie_MB_per_row=mb(p1, p2))


def replay(data):
    headers, windows, rows = read_trace(data)
    for config in POLICIES:
        host, stream = Counter(), Counter()
        landed = 0
        for layer, initial in enumerate(headers):
            blob = IQ2 if layer in MIXED else IQ1
            h, s, a = replay_layer(initial, windows[layer], blob, *config)
            host[blob] += h
            stream[blob] += s
            landed += a
        yield aggregate(config, rows, host[IQ1], host[IQ2], stream[IQ1], stream[IQ2], landed)


def check_table():
    fields = ('rows', 'host_iq1', 'host_iq2', 'pcie_iq1', 'pcie_iq2', 'landings')
    with DATA.open(newline='') as f:
        for config, row in zip(POLICIES, csv.DictReader(f), strict=True):
            result = aggregate(config, *(int(row[k]) for k in fields))
            require(row == {k: str(v) for k, v in result.items()}, 'inconsistent aggregate')
            yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('trace', nargs='?', type=Path, help='private DS4_ROUTE_TRACE file')
    args = parser.parse_args()
    for blob, expected in ((IQ1, '0011112'), (IQ2, '0011122')):
        require(''.join(str(pulls(blob, n)) for n in range(7)) == expected, 'plan105 split table')
    results = list(replay(args.trace.read_bytes()) if args.trace else check_table())
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
