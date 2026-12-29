#!/usr/bin/env python3
"""Count held rank131 visits with both resident and pulled groups.

The default run checks public aggregates. Use --trace with the local route
archive to verify exact counts. --write regenerates the stage bounds and,
when given --trace, the joint counts. Only aggregate values leave the replay.

Each visit is one trunk layer in one window. Each group is one distinct
expert in a visit. Picks include repeated uses. Before fetch, the resident
share of device work is resident_groups / device_groups (or the picks ratio).
Use the same ratio with both fields suffixed _in_both for visits that can
overlap these two sources. Divide resident_groups_in_both by device_groups
for the contribution to the whole band. These counts imply no elapsed time.
"""
import argparse
from collections import Counter, defaultdict
import csv
import io
from decimal import Decimal
from maya_stages import STAGES
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_ready169 as ready
import maya_reuse as reuse
import maya_vote138 as vote
from maya_cache_replay import DATA, LAYERS, read_trace, replay_layer, require

BANDS = ((2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (2, 3), (4, 6), (2, 6))
UNITS = ('groups', 'picks')
JOINT = ('both_visits', 'resident_groups_in_both', 'resident_picks_in_both')
FIELDS = ('width_min', 'width_max', 'windows', 'visits', 'resident_visits', 'pull_visits',
          'both_visits', *(lane + '_' + unit + suffix for lane in (*reuse.LANES, 'device')
                           for unit in UNITS for suffix in ('', '_in_both')))


class Joint(vote.Decisions):
    """Observe the sorted plan before replay_layer admits any transfers."""

    def __init__(self, windows, blob, counts, hist, batches):
        super().__init__(windows, blob)
        self.counts, self.hist, self.batches = counts, hist, batches

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width, uses, _ = self.windows[self.t]
        hits = uses.keys() - self.misses
        pulled, cpu = self.plans[-1], candidates[planned:]
        both = bool(hits and pulled)
        cell = self.counts[width]
        cell['visits'] += 1
        cell['resident_visits'] += bool(hits)
        cell['pull_visits'] += bool(pulled)
        cell['both_visits'] += both
        for lane, source in (('resident', hits), ('pulled', pulled), ('cpu', cpu)):
            for unit, n in zip(UNITS, (len(source), sum(uses[e] for e in source)), strict=True):
                key = lane + '_' + unit
                cell[key] += n
                cell[key + '_in_both'] += n if both else 0

        reuse.count_window(self.hist, width, self.blob, uses, candidates, planned)
        batch = self.batches[width, reuse.FORMATS[self.blob]]
        ready.observe(batch, [uses[e] for e in cpu])
        batch['pull_batches'] += bool(pulled)
        batch['pull_experts'] += planned


def replay(trace, marginal, baseline):
    # read_trace builds each Counter in router order, as in mask208.archive.
    initial, windows, _ = read_trace(trace.read_bytes())
    refs = [r for r in vote.load(vote.LAYERS_CSV) if r['policy'] == 'rank131']
    counts, hist, batches = (defaultdict(Counter) for _ in range(3))
    widths = Counter(w for w, _, _ in windows[0][vote.CUT:])
    require(sum(widths.values()) == vote.CUT and sum(w*n for w, n in widths.items()) == 6255,
            'held census')
    for i, (header, layer, ref) in enumerate(zip(initial, windows, refs, strict=True)):
        x = vote.features(layer)
        fixed = vote.forecast(x, x, fixed=True).astype('int32')

        def rank(t, e, f, last=None):
            return int(fixed[t, e]) + 512*f

        group, blob = layer[vote.CUT:], vote.size(i)
        probe = Joint(group, blob, counts, hist, batches)
        h, p, a = replay_layer(header, group, blob, 'lfu', 32, True, len(header)-1,
                               probe=probe, retention=rank, promote=rank)
        rows, host, link, cpu = map(sum, zip(*probe.groups.values()))
        require((ref['layer'], ref['slots'], ref['rows'], host, link) == (i, len(header)-1, rows, h, p)
                and (h, p, a, cpu) == tuple(ref[k] for k in vote.FIELDS), 'policy mismatch')

    # Rebuild every field, including multiplicity bins and split CPU entries,
    # for all held widths and both formats before selecting the requested bands.
    actual = [reuse.record('held', 'rank131', w, n, blob, lane, hist[w, blob, lane])
              for w, n in sorted(widths.items()) for blob in reuse.FORMATS for lane in reuse.LANES]
    require(actual == marginal, 'reuse mismatch')
    jobs = [dict(width=w, down=fmt, **{k: c[k] for k in ready.FIELDS[2:]})
            for (w, fmt), c in sorted(batches.items())]
    require(jobs == baseline, 'ready mismatch')
    return [aggregate(counts, lo, hi) for lo, hi in BANDS]


def aggregate(counts, lo, hi):
    total = Counter()
    for w in range(lo, hi+1):
        total.update(counts[w])
    for unit in UNITS:
        for suffix in ('', '_in_both'):
            key = '_' + unit + suffix
            total['device' + key] = total['resident' + key] + total['pulled' + key]
    windows, remainder = divmod(total['visits'], LAYERS)
    require(not remainder, 'window count')
    return dict(width_min=lo, width_max=hi, windows=windows, **total)


BINS = {'empty': 0, 'one': 1, 'two': 2, 'three': 3, 'four_to_six': 4, 'seven_plus': 7}

def read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def pct(n, d):
    return f'{Decimal(n) * 100 / d:.6f}'


def band(lo, hi):
    return str(lo) if lo == hi else f'{lo}-{hi}'


def joint_bounds(width, batch, groups, picks):
    """Bound co-occurrence separately within each (width, down) cell.

    Each CPU entry consumes at least one of the 6*T picks. Sort the resulting
    upper capacities for resident picks from largest to smallest. If there are
    N no-pull visits and B both visits, resident picks fit in at most the first
    N+B capacities minus B (one pull each). The first N alone also cap how
    many resident groups or picks could be outside visits with both origins.
    """
    visits, pulls = batch['layer_windows'], batch['pull_batches']
    caps = [6 * width - floor for name, floor in BINS.items() for _ in range(batch[name])]
    require(len(caps) == visits and 0 <= pulls <= visits, 'invalid visit histogram')
    n = visits - pulls
    outside = sum(caps[:n])
    missing = picks - outside
    low = 0
    for capacity in caps[n:]:
        if missing <= 0:
            break
        low += 1
        missing -= capacity - 1
    high = min(pulls, groups)
    require(missing <= 0 and low <= high, 'infeasible resident counts')
    return dict(both_visits_lo=low, both_visits_hi=high,
                resident_groups_in_both_lo=max(low, groups - outside),
                resident_groups_in_both_hi=min(groups, (6 * width - 1) * pulls),
                resident_picks_in_both_lo=max(low, picks - outside),
                resident_picks_in_both_hi=min(picks, (6 * width - 1) * pulls))


def check(rows, marginal, baseline):
    singles = {}
    for (lo, hi), row in zip(BANDS, rows, strict=True):
        require(tuple(row) == FIELDS and (row['width_min'], row['width_max']) == (lo, hi)
                and all(type(n) is int and n >= 0 for n in row.values()), 'count layout')
        if lo != hi:
            require(row == aggregate(singles, lo, hi), 'band mismatch')
            continue
        singles[lo] = {k: v for k, v in row.items() if k not in ('width_min', 'width_max', 'windows')}
        require(row == aggregate(singles, lo, hi), 'device totals')
        jobs = [r for r in baseline if r['width'] == lo]
        n, h, p, b = (row[k] for k in ('visits', 'resident_visits', 'pull_visits', 'both_visits'))
        require(n == sum(r['layer_windows'] for r in jobs) and p == sum(r['pull_batches'] for r in jobs)
                and 0 <= b <= min(h, p) and h+p-b == n, 'visit partition')
        for lane in reuse.LANES:
            part = [r for r in marginal if r['width'] == lo and r['lane'] == lane]
            for unit in UNITS:
                key = lane + '_' + unit
                require(row[key] == sum(r[unit] for r in part) >= row[key + '_in_both'], 'lane count')
            groups, picks = (row[lane + '_' + key + '_in_both'] for key in UNITS)
            other_groups = row[lane + '_groups'] - groups
            other_picks = row[lane + '_picks'] - picks
            require(groups <= picks <= lo*groups and other_groups <= other_picks <= lo*other_groups,
                    'multiplicity')
            if lane != 'cpu':
                outside = (h if lane == 'resident' else p) - b
                require(outside <= other_groups <= 6*lo*outside, 'single-source visits')
        require(min(row['resident_groups_in_both'], row['pulled_groups_in_both']) >= b
                and row['device_picks_in_both'] + row['cpu_picks_in_both'] == 6*lo*b
                and row['device_picks'] + row['cpu_picks'] == 6*lo*n, 'pick partition')
        # Public marginals constrain the private joint counts even without the archive.
        limits = Counter()
        for job in jobs:
            res, = [r for r in marginal if r['width'] == lo and r['down'] == job['down'] and r['lane'] == 'resident']
            limits.update(joint_bounds(lo, job, res['groups'], res['picks']))
        require(all(limits[k+'_lo'] <= row[k] <= limits[k+'_hi'] for k in JOINT), 'joint bounds')


def bounds(data):
    for task, expected, prefill in (('A1', 852, 54), ('B1', 1368, 23)):
        records = read(data / f'maya-stages-114-{task.lower()}-solo.csv')
        events = []
        for i, row in enumerate(records):
            w, win = int(row['width']), int(row['window'])
            require(win == 7 + 3 * i and int(row['layer']) == (win - 1) // 3 % 40 and
                    1 <= w <= 16 and int(row['path']) == (1 if w == 1 else 2) and
                    row['phase'] in ('decode', 'prefill'), 'invalid stage sample')
            if row['phase'] != 'decode':
                continue
            t = {name: Decimal(row[name + '_ms']) for name in STAGES}
            require(all(x.is_finite() and x >= 0 for x in t.values()), 'invalid stage time')
            events.append((w, sum(t.values()), t['transfer'], t['experts'], t['router_shared']))
        require(len(events) == expected and len(records) == expected + prefill, 'wrong sample count')
        total = sum(e[1] for e in events)
        for lo, hi in BANDS:
            rows = [e for e in events if lo <= e[0] <= hi]
            cap = sum(min(t, e) for _, _, t, e, r in rows)
            extra = sum(min(t, e + r) for _, _, t, e, r in rows)
            require(rows and 0 <= cap <= extra < total, 'invalid overlap caps')
            yield dict(protocol='114-solo', task=task, width=band(lo, hi), samples=len(rows),
                       all_decode_samples=len(events), all_decode_sampled_ms=total,
                       band_sampled_ms=sum(e[1] for e in rows), transfer_ms=sum(e[2] for e in rows),
                       experts_ms=sum(e[3] for e in rows), router_shared_ms=sum(e[4] for e in rows),
                       expert_cap_ms=cap, expert_cap_pct=pct(cap, total),
                       expert_router_shared_cap_ms=extra, expert_router_shared_cap_pct=pct(extra, total))


def render(rows, fields=FIELDS):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='local archive for an in-memory replay')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    joint = DATA.with_name('maya-exact209.csv')
    timing = DATA.with_name('maya-bounds209.csv')
    marginal = [r for r in reuse.read_public() if (r['scope'], r['policy']) == ('held', 'rank131')]
    baseline = ready.read()
    ready.check(baseline)
    if args.trace:
        rows = replay(args.trace, marginal, baseline)
    else:
        rows = [{k: int(v) for k, v in r.items()} for r in read(joint)]
    check(rows, marginal, baseline)
    times = list(bounds(DATA.parent))
    for file, payload in ((joint, render(rows)), (timing, render(times, list(times[0])))):
        if args.write and (file == timing or args.trace):
            file.write_bytes(payload)
        require(file.read_bytes() == payload, 'different aggregate CSV')
        print('PASS ', file.name)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, ImportError) as error:
        sys.exit(f'Aggregate validation failed ({type(error).__name__}).')
