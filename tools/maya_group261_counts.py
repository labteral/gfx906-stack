#!/usr/bin/env python3
"""Replay held rank131 grouping work. Export only pooled counts, never routes."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import LAYERS, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import fixed_order
from maya_retention import CUT
from maya_reuse import check, read_public, OUT as SOURCE

CSV = SOURCE.with_name('maya-group261-work.csv')
FIELDS = ('width', 'windows', 'visits', 'picks', 'groups', 'serial_comparisons', 'wave_iterations',
          'wave_p50', 'wave_p95', 'wave_max')


def references():
    data = read_public()
    check(data)
    refs = {}
    for r in data:
        w = r['width']
        if r['scope'] == 'held' and r['policy'] == 'rank131' and r['lane'] != 'cpu' and 2 <= w <= 8:
            stats = refs.setdefault(w, dict(windows=r['windows'], visits=r['windows']*LAYERS, picks=0, groups=0))
            for key in ('picks','groups'):
                stats[key] += r[key]
    return refs


def validate(rows):
    refs = references()
    require([r['width'] for r in rows] == sorted(refs), 'window coverage')
    for r in rows:
        w = r['width']
        require(tuple(r) == FIELDS and all(r[k] == v for k,v in refs[w].items()), 'group census mismatch')
        n, g, p = r['visits'], r['groups'], r['picks']
        require(g == r['wave_iterations'] and g <= p <= n*6*w and
                0 <= r['wave_p50'] <= r['wave_p95'] <= r['wave_max'] <= 6*w, 'wave counts')
        # Each first encounter scans all previous groups. A repeated pick
        # scans at least one group, up to the number of groups then live.
        low, rem = divmod(g,n)
        floor = n*low*(low-1)//2 + rem*low + p-g
        require(floor <= r['serial_comparisons'] <= p*r['wave_max'], 'serial comparison bounds')
    return rows


def load():
    with CSV.open() as f:
        return validate([{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)])


class Observer:
    def __init__(self, windows, hist, stream):
        self.windows, self.hist, self.stream = windows, hist, stream

    def begin(self, t, width, capacity):
        return capacity, ()

    def land(self, t, cache, past, candidates, planned, selected, displaced):
        w,picks,_ = self.windows[t]
        if not 2 <= w <= 8:
            return
        cpu = set(candidates[planned:])
        first = {}
        compares = live = 0
        # Per-window ordinals preserve exact equality, holes and member
        # order. The optional in-memory pipe contains no expert identifiers.
        if self.stream is not None:
            self.stream.append(w)
        for e in picks:
            ordinal = 0
            if e not in cpu:
                live += 1
                compares += first.get(e, len(first))
                ordinal = first.setdefault(e, len(first)+1)
            if self.stream is not None:
                self.stream.append(ordinal)
        self.hist[w].append((len(first),live,compares))


def replay(trace, stream=None):
    headers, ordered, _ = read_trace(trace.read_bytes(), ordered=True)
    hist = defaultdict(list)
    for layer, initial in enumerate(headers):
        windows = [(w,Counter(p),m) for w,p,m in ordered[layer]]
        held = windows[CUT:]
        table = fixed_order(windows[:CUT], held)

        def rank(t,e,f,last=None):
            return table[t][e] + 512*f
        obs = Observer(ordered[layer][CUT:], hist, stream)
        replay_layer(initial, held, size(layer), 'lfu', 32, True, retention=rank, promote=rank, layout=obs)
    rows = []
    for width, visits in sorted(hist.items()):
        groups, picks, compares = zip(*visits)
        g = sorted(groups)
        n = len(g)
        require(n % LAYERS == 0, 'partial windows')
        rows.append(dict(zip(FIELDS,(width, n//LAYERS, n, sum(picks), sum(g), sum(compares), sum(g),
                                    g[(n-1)//2], g[(95*n-1)//100], g[-1]), strict=True)))
    return validate(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='optional private route archive')
    opt = parser.parse_args()
    rows = replay(opt.trace) if opt.trace else load()
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
