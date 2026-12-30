#!/usr/bin/env python3
"""Check how the one fixed XS expert per layer changes two cache replays.

The public audit needs only aggregate counts. --trace and --maya require
private routes and a pinned local Git object. Never print expert indices.
"""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import struct
import subprocess as sp
import sys

from maya_anchor135 import PIN
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import STRIDE, ranking, shortlists, size
from maya_policy_replay import BLOCKS_CSV, CUT, Work, fixed_order

PUBLIC = BLOCKS_CSV.with_name('maya-static171.csv')
SHIPPED = '44fb8ea94ba449b1eb2218e867453ff432613ac7fa285ba7087bd683296c97e2'
PROFILES = ('header', 'shipped', 'prefix')
POLICIES = ('rank131', 'votes')
FIELDS = ('rows', 'host', 'pulls', 'cpu_picks')


def profile(raw):
    require(len(raw) in (40*384*4, 43*384*4), 'profile length')
    # Only the trunk participates. Maya stable-sorts the counts in
    # descending order with increasing index as its tie break.
    rows = struct.iter_unpack('<384I', raw[:LAYERS*384*4])
    return [max(range(384), key=row.__getitem__) for row in rows]


def first(train):
    counts = Counter()
    for width, picks, _ in train:
        require(sum(picks.values()) == 6*width, 'incomplete training window')
        counts.update(picks)
    return max(range(384), key=counts.__getitem__)


def shipped_counts(maya):
    raw = sp.check_output(['git', '--no-replace-objects', '-C', maya, 'show',
                           PIN + ':data/expert-profile-ds4.bin'], stderr=sp.DEVNULL)
    require(hashlib.sha256(raw).hexdigest() == SHIPPED, 'unexpected upstream profile')
    return raw


def shipped_profile(maya):
    return profile(shipped_counts(maya))


def replay(trace, maya):
    shipped = shipped_profile(maya)
    headers, windows, _ = read_trace(trace.read_bytes())
    test = [layer[CUT:] for layer in windows]
    lists = list(shortlists(test))
    totals = {}
    overlap = Counter()
    for layer, header in enumerate(headers):
        train, group = windows[layer][:CUT], test[layer]
        blob = size(layer)
        fixed = fixed_order(train, group)

        def control(t, e, f, last=None):
            return fixed[t][e] + 512*f

        votes = ranking(group, (row[layer // STRIDE] for row in lists))
        for name, static in zip(PROFILES, (header[0], shipped[layer], first(train))):
            overlap[name, blob] += static == header[0]
            for policy, rank in zip(POLICIES, (control, votes)):
                probe = Work(group, blob)
                # Supply the fixed entry separately from the original slot budget.
                h, p, _ = replay_layer((static,), group, blob, 'lfu', 32, True, len(header)-1,
                                       probe=probe, retention=rank, promote=rank)
                require((h, p) == tuple(sum(g[k] for g in probe.groups.values()) for k in (1, 2)),
                        'planner accounting')
                for (block, widths), vals in probe.groups.items():
                    key = name, policy, blob, block, widths
                    sums = totals.setdefault(key, [vals[0], 0, 0, 0])
                    require(vals[0] == sums[0], 'layer rows')
                    for k in range(1, 4):
                        sums[k] += vals[k]
    return [dict(profile=name, policy=policy, blob=blob, same_as_header=overlap[name, blob],
                 block=b, widths=w, **dict(zip(FIELDS, vals)))
            for (name, policy, blob, b, w), vals in sorted(totals.items())]


def check(rows):
    with BLOCKS_CSV.open() as stream:
        base = {(r['policy'], int(r['blob']), int(r['block']), r['widths']):
                tuple(int(r[k]) for k in FIELDS) for r in csv.DictReader(stream)
                if r['fold'] == 'held' and r['policy'] in POLICIES}
    # The first block contains no widths above six.
    require(base.keys() == {(p, f, b, w) for p in POLICIES for f in (IQ1, IQ2)
                            for b in range(3) for w in ('1-6', '7-16') if b or w == '1-6'},
            'incomplete reference')
    seen, same = set(), {}
    total = Counter()
    for r in rows:
        name, policy, blob = r['profile'], r['policy'], int(r['blob'])
        key = policy, blob, int(r['block']), r['widths']
        require(name in PROFILES and key in base and (name, key) not in seen, 'invalid profile cell')
        seen.add((name, key))
        n, h, p, cpu = vals = tuple(int(r[k]) for k in FIELDS)
        layers = 28 if blob == IQ1 else 12
        matches = int(r['same_as_header'])
        require(0 <= matches <= layers and same.setdefault((name, blob), matches) == matches, 'overlap')
        require(n == base[key][0] and 0 <= p <= h <= 6*n*layers and
                h-p <= cpu <= 6*n*layers-p, 'work bounds')
        if name == 'header':
            require(vals == base[key] and matches == layers, 'changed published control')
        total[name, policy, 'bytes'] += p * blob
        total[name, policy, 'cpu'] += cpu
    require(len(seen) == len(PROFILES)*len(base), 'missing cell')
    n = sum(v[0] for k, v in base.items() if k[:2] == ('rank131', IQ1))
    require(n == 6255, 'held rows')
    for name in PROFILES:
        for policy in POLICIES:
            mb = total[name, policy, 'bytes'] / (1e6*n)
            matches = sum(same[name, blob] for blob in (IQ1, IQ2))
            print(name, policy, 'matching layers', matches, f'planned MB/row {mb:.3f}',
                  'CPU picks', total[name, policy, 'cpu'], file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--maya', type=Path)
    args = parser.parse_args()
    require(bool(args.trace) == bool(args.maya), 'replay requires --trace and --maya')
    if args.trace:
        rows = replay(args.trace, args.maya)
        check(rows)
        out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    else:
        with PUBLIC.open() as stream:
            check(list(csv.DictReader(stream)))


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, sp.CalledProcessError):
        sys.exit('FAIL  verify the aggregate table or the local route and profile inputs')
