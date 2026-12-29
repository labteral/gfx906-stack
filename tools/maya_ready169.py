#!/usr/bin/env python3
"""Replay CPU batch sizes for the rank131 IQ queue or check aggregate counts without a trace."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import DATA, LAYERS, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import LAYERS_CSV, Work, fixed_order, load
from maya_retention import CUT
from maya_reuse import FORMATS, read_public

TABLE = DATA.with_name('maya-ready169.csv')
BINS = ('empty', 'one', 'two', 'three', 'four_to_six', 'seven_plus')
FIELDS = ('width', 'down', 'layer_windows', *BINS, 'entries', 'picks', 'eligible_batches',
          'eligible_entries', 'eligible_picks', 'all_singleton_batches', 'mixed_batches',
          'pull_batches', 'pull_experts')


def observe(cell, widths):
    """Match the eight-slot LaneEnt limit. Counts describe jobs, never token identities."""
    entries = [min(n-i, 8) for n in widths for i in range(0, n, 8)]
    n = len(entries)
    cell['layer_windows'] += 1
    cell[BINS[n if n < 4 else 4 if n <= 6 else 5]] += 1
    cell['entries'] += n
    cell['picks'] += sum(entries)
    if n >= 2:
        cell['eligible_batches'] += 1
        cell['eligible_entries'] += n
        cell['eligible_picks'] += sum(entries)
        cell['all_singleton_batches'] += max(entries) == 1
        cell['mixed_batches'] += min(entries) != max(entries)


class Ready(Work):
    def __init__(self, windows, blob, hist, visit=None):
        super().__init__(windows, blob)
        self.hist = hist
        self.visit = visit

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width, counts, _ = self.windows[self.t]
        cell = self.hist[width, FORMATS[self.blob]]
        sizes = [counts[e] for e in candidates[planned:]]
        observe(cell, sizes)
        if self.visit:
            self.visit(width, FORMATS[self.blob], sizes)
        cell['pull_batches'] += planned > 0
        cell['pull_experts'] += planned


def replay(data, visit=None):
    headers, windows, _ = read_trace(data)
    hist = defaultdict(Counter)
    refs = {r['layer']: r for r in load(LAYERS_CSV) if r['policy'] == 'rank131'}
    for i, initial in enumerate(headers):
        group = windows[i][CUT:]
        table = fixed_order(windows[i][:CUT], group)

        def rank(t, e, f, last=None):
            return table[t][e] + 512*f

        probe = Ready(group, size(i), hist, visit)
        h, p, a = replay_layer(initial, group, size(i), 'lfu', 32, True, probe=probe, retention=rank, promote=rank)
        rows, host, link, cpu = map(sum, zip(*probe.groups.values()))
        require((host, link) == (h, p) and (len(initial)-1, rows, h, p, a, cpu) ==
                tuple(refs[i][k] for k in ('slots', 'rows', 'host', 'pulls', 'admissions', 'cpu_picks')),
                'mismatched layer placement')
    return [dict(width=w, down=fmt, **{k: v[k] for k in FIELDS[2:]}) for (w, fmt), v in sorted(hist.items())]


def read():
    with TABLE.open() as stream:
        return [{k: v if k == 'down' else int(v) for k, v in r.items()} for r in csv.DictReader(stream)]


def check(rows):
    held = [r for r in read_public() if r['scope'] == 'held' and r['policy'] == 'rank131']
    refs = {(r['width'], r['down']): r for r in held if r['lane'] == 'cpu'}
    pulls = {(r['width'], r['down']): r['groups'] for r in held if r['lane'] == 'pulled'}
    layers = Counter(FORMATS[size(i)] for i in range(LAYERS))
    require([(r['width'], r['down']) for r in rows] == sorted(refs), 'batch coverage')
    for r in rows:
        require(tuple(r) == FIELDS and all(isinstance(v, int) and v >= 0 for k, v in r.items() if k != 'down'),
                'unexpected batch field')
        ref = refs[r['width'], r['down']]
        require(r['width'] > 1 or r['seven_plus'] == 0, 'too many experts for one row')
        require(r['layer_windows'] == ref['windows'] * layers[r['down']] == sum(r[k] for k in BINS),
                'layer or batch counts')
        require(r['entries'] == ref['passes8'] and r['picks'] == ref['picks'], 'different CPU groups or picks')
        require(r['pull_batches'] <= r['layer_windows'] and
                r['pull_batches'] <= r['pull_experts'] == pulls[r['width'], r['down']] <=
                min(16, 6*r['width']) * r['pull_batches'], 'different planned transfers')
        n = r['eligible_batches']
        low = 2*r['two'] + 3*r['three'] + 4*r['four_to_six'] + 7*r['seven_plus']
        high = 2*r['two'] + 3*r['three'] + 6*r['four_to_six'] + 6*r['width']*r['seven_plus']
        require(n == r['layer_windows'] - r['empty'] - r['one'] and
                low <= r['eligible_entries'] == r['entries'] - r['one'] <= high and
                r['eligible_entries'] <= r['eligible_picks'] <= 6*r['width']*n and
                r['one'] <= r['picks']-r['eligible_picks'] <= r['one']*min(8, r['width']), 'candidate totals')
        multi = ref['groups'] - ref['n1']
        require(ref['groups'] == ref['passes8'] and r['all_singleton_batches'] + r['mixed_batches'] <= n and
                0 <= n-r['all_singleton_batches'] <= multi and
                r['mixed_batches'] <= r['eligible_picks'] - r['eligible_entries'], 'multiplicity')
    require(sum(r['layer_windows'] for r in rows) == LAYERS*CUT, 'missing windows')
    return Counter({k: sum(r[k] for r in rows) for k in FIELDS[2:]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', type=Path, help='local archive for an optional replay')
    parser.add_argument('--emit', action='store_true', help='emit the recomputed aggregate CSV')
    opt = parser.parse_args()
    require(not opt.emit or opt.trace, '--emit requires --trace')
    rows = replay(opt.trace.read_bytes()) if opt.trace else read()
    summary = check(rows)
    if opt.emit:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:
        require(read() == rows, 'different batch census')
    print('PASS ', dict(summary), file=sys.stderr)
