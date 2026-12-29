#!/usr/bin/env python3
"""Replay prefix-frequency reservations in Maya XS on a local archive (NumPy).

Keep the lowest initial index fixed and leave the spare untouched in each layer.
Reserve extra slots by pick count in the first 1,815 windows. Assume these slots
are loaded at startup, outside the measured second half. Start the remaining
dynamic slots and online history empty. Use the same routes for all six runs.

CSV rows pool all trunk layers at one exact width. Budgets repeat across widths.
resident_pct includes fixed, reserved and dynamic picks before the split, with
repeats. Landings are capped by unprotected dynamic slots per layer-window.
Plan105 charges all pulls. staged_bytes and staged_picks are the subsets of
pcie_bytes and pulled_picks served without a landing. All bytes are modeled.
"""
import argparse
from collections import Counter, defaultdict
import mmap
from pathlib import Path
import sys

from maya_cache_replay import IQ1, IQ2, LAYERS, RESIDENT_SLOTS, read_trace, replay_layer, require
from maya_policy import STRIDE, ranking, shortlists, size
from maya_policy_replay import CUT, Work, fixed_order, write

PERCENTAGES = (0, 25, 50)
BUDGET = 5_453_383_680
# Original maya_policy_replay.fold on the held half, without reading any tables.
# Distinct misses, pulls, landings, CPU picks, logical host and planned PCIe bytes.
CONTROLS = {
    'rank131': (588460, 175811, 168422, 420595, 4_207_847_546_880, 1_258_915_276_800),
    'votes': (580192, 173351, 165873, 414542, 4_149_198_766_080, 1_241_448_007_680),
}


def allocation(slots, pct):
    """Round down within each format, apportion by largest remainder then layer."""
    require(pct in PERCENTAGES and len(slots) == LAYERS and min(slots) > 0, 'slot layout')
    reserved = [n*pct // 100 for n in slots]
    for blob in (IQ1, IQ2):
        layers = [i for i in range(LAYERS) if size(i) == blob]
        target = sum(slots[i] for i in layers)*pct // 100
        extra = target - sum(reserved[i] for i in layers)
        eligible = [i for i in layers if reserved[i]+1 < slots[i]]
        eligible.sort(key=lambda i: (-(slots[i]*pct % 100), i))
        require(extra <= len(eligible), 'insufficient dynamic slots')
        for i in eligible[:extra]:
            reserved[i] += 1
    return reserved


def frequent(train, static):
    """Count all prefix picks. Prefer the smaller index on equal counts."""
    counts = Counter()
    for width, picks, _ in train:
        require(sum(picks.values()) == 6*width, 'incomplete training window')
        counts.update(picks)
    counts.pop(static, None)
    return sorted(counts, key=lambda e: (-counts[e], e))


class Coverage(Work):
    """Audit the planner against the complete routes, before removing fixed hits."""

    def __init__(self, windows, blob, reserved, capacity):
        super().__init__(windows, blob)
        self.reserved = reserved
        self.capacity = capacity
        self.widths = defaultdict(Counter)

    def predict(self, t, cache, static, past):
        super().predict(t, cache, static, past)
        self.misses.difference_update(self.reserved)
        counts = self.windows[t][1]
        hits = cache & counts.keys()
        require(len(cache) <= self.capacity and self.reserved.isdisjoint(cache), 'overlapping slots')
        # Empty slots and evictable non-hits are both valid landing destinations.
        self.available = self.capacity - len(hits)
        self.dynamic = sum(counts[e] for e in hits)
        self.fixed = counts.get(static, 0)

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width, counts, _ = self.windows[self.t]
        pinned = sum(counts[e] for e in self.reserved & counts.keys())
        landed = min(planned, self.available)
        pulled = sum(counts[e] for e in candidates[:planned])
        cpu = sum(counts[e] for e in candidates[planned:])
        require(self.fixed + pinned + self.dynamic + pulled + cpu == 6*width, 'lost picks')
        self.widths[width].update(
            groups=len(counts), host=len(candidates), pulls=planned, landings=landed,
            fixed_picks=self.fixed, reserved_picks=pinned, dynamic_picks=self.dynamic,
            pulled_picks=pulled, cpu_picks=cpu, host_bytes=len(candidates)*self.blob,
            pcie_bytes=planned*self.blob, staged_bytes=(planned-landed)*self.blob,
            staged_picks=sum(counts[e] for e in candidates[landed:planned]))


def run_layer(header, group, blob, reserved, rank):
    capacity = len(header)-1-len(reserved)
    require(header[0] not in reserved and capacity > 0, 'invalid reservation')
    probe = Coverage(group, blob, reserved, capacity)
    # Only the cache sees a filtered view. Keep the original width, insertion
    # order and counts. Removing permanent hits leaves LFU32 for every other
    # expert unchanged. Both predictors see all original picks, including hits.
    visible = group
    if reserved:
        visible = [(w, {e: n for e, n in counts.items() if e not in reserved}, 0)
                   for w, counts, _ in group]
    result = replay_layer(header, visible, blob, 'lfu', 32, True, capacity,
                          probe=probe, retention=rank, promote=rank)
    totals = sum(probe.widths.values(), Counter())
    _, host, pulls, cpu = map(sum, zip(*probe.groups.values()))
    require(result == (host, pulls, totals['landings']) and
            (host, pulls, cpu) == (totals['host'], totals['pulls'], totals['cpu_picks']),
            'planner accounting')
    return probe.widths


def evaluate(headers, windows):
    slots = [len(h)-1 for h in headers]
    require(sum(slots) == RESIDENT_SLOTS-LAYERS and
            sum(n*size(i) for i, n in enumerate(slots)) == BUDGET, 'dynamic budget')
    require(len(windows) == LAYERS and all(len(g) == 2*CUT for g in windows), 'window count')
    layouts = {pct: allocation(slots, pct) for pct in PERCENTAGES}
    held = [layer[CUT:] for layer in windows]
    visits = Counter(w for w, _, _ in held[0])
    require(sum(w*n for w, n in visits.items()) == 6255, 'held rows')
    choices = list(shortlists(held))
    totals = defaultdict(Counter)
    for i, header in enumerate(headers):
        train, group = windows[i][:CUT], held[i]
        order = frequent(train, header[0])
        fixed = fixed_order(train, group)

        def rank131(t, e, f, last=None):
            return fixed[t][e] + 512*f

        votes = ranking(group, (row[i // STRIDE] for row in choices))
        for pct, layout in layouts.items():
            pinned = frozenset(order[:layout[i]])
            require(len(pinned) == layout[i], 'insufficient prefix coverage')
            for policy, rank in (('rank131', rank131), ('votes', votes)):
                widths = run_layer(header, group, size(i), pinned, rank)
                for width, counts in widths.items():
                    totals[policy, pct, width].update(counts)

    rows = []
    for policy, reference in CONTROLS.items():
        control = sum((totals[policy, 0, w] for w in visits), Counter())
        fields = ('host', 'pulls', 'landings', 'cpu_picks', 'host_bytes', 'pcie_bytes')
        require(tuple(control[k] for k in fields) == reference, 'control mismatch')
        for pct, layout in layouts.items():
            reserved = sum(n*size(i) for i, n in enumerate(layout))
            require(100*reserved <= pct*BUDGET, 'reservation exceeds target')
            for w, n in sorted(visits.items()):
                work = totals[policy, pct, w]
                picks = 6*LAYERS*n*w
                hits = work['fixed_picks'] + work['reserved_picks'] + work['dynamic_picks']
                require(hits + work['pulled_picks'] + work['cpu_picks'] == picks, 'width coverage')
                rows.append(dict(policy=policy, reserve_pct=pct, width=w, windows=n, rows=n*w,
                                 reserved_slots=sum(layout), dynamic_slots=sum(slots)-sum(layout),
                                 reserved_bytes=reserved, dynamic_bytes=BUDGET-reserved, picks=picks,
                                 resident_pct=f'{100*hits/picks:.6f}', **work))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', required=True, help='explicit local route archive (read only)')
    parser.add_argument('--csv', action='store_true', help='write exact-width aggregates to stdout')
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        parser.error('unexpected arguments')
    if '://' in args.trace or args.trace.startswith(('//', '\\\\')) or not Path(args.trace).is_file():
        parser.error('expected a local regular file')
    with Path(args.trace).open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        headers, windows, _ = read_trace(data)
    rows = evaluate(headers, windows)
    if args.csv:
        write(rows)
        return
    for policy in CONTROLS:
        for pct in PERCENTAGES:
            part = [r for r in rows if r['policy'] == policy and r['reserve_pct'] == pct]
            n = sum(r['rows'] for r in part)
            cpu = sum(r['cpu_picks'] for r in part)
            link = sum(r['pcie_bytes'] for r in part)
            hits = sum(r['picks'] - r['pulled_picks'] - r['cpu_picks'] for r in part)
            print(f"{policy:7} {pct:2}%  {part[0]['reserved_slots']:3} reserved  {n} held rows  "
                  f"{hits/(6*LAYERS*n):.2%} resident  {cpu} CPU picks  {link/n/1e6:.3f} PCIe MB/row")


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f'Reserve replay failed ({type(error).__name__}). Check local archive, NumPy and controls.')
