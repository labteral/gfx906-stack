#!/usr/bin/env python3
"""Check Maya XS reuse aggregates, or regenerate them from a private archive.

The archive records residency before the split. Plan105 assigns whole miss
groups to the pull and CPU lanes. Histograms use one bin per multiplicity
and pool all layers of one format, without preserving order or identities.
"""
import argparse
import csv
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

from maya_cache_replay import (DATA, IQ1, IQ2, LAYERS, ROWS, check_table, pulls,
                               read_trace, replay_layer, require)
from maya_policy import STRIDE, ranking, shortlists, size
from maya_policy_replay import BLOCKS_CSV, LAYERS_CSV, Work, fixed_order, load
from maya_retention import CUT, OUT as RETENTION

OUT = DATA.with_name('maya-reuse.csv')
FORMATS = {IQ1: 'IQ1_S', IQ2: 'IQ2_XXS'}
LANES = ('resident', 'pulled', 'cpu')
VIEWS = (('all', 'recorded'), ('held', 'recorded'), ('held', 'rank131'), ('held', 'votes'))
BINS = tuple(f'n{i}' for i in range(1, 17))


def count_window(hist, width, blob, counts, candidates, planned):
    """Charge each distinct expert once, before any admission or entry splitting."""
    hits = counts.keys() - candidates
    hist[width, blob, 'resident'].update(counts[e] for e in hits)
    hist[width, blob, 'pulled'].update(counts[e] for e in candidates[:planned])
    hist[width, blob, 'cpu'].update(counts[e] for e in candidates[planned:])


def recorded(data, headers, windows):
    """Recover flags discarded by read_trace, only after it validated the same bytes."""
    pos = 4 * sum(3 + len(h) for h in headers)
    full, held = defaultdict(Counter), defaultdict(Counter)
    step = 0
    while pos < len(data):
        _, layer, width, k = struct.unpack_from('<4i', data, pos)
        n = width * k
        start = pos + 16
        pos = start + 5*n
        if layer >= LAYERS:
            continue
        picks = struct.unpack_from(f'<{n}i', data, start)
        flags = data[start+4*n:pos]
        w, counts, misses = windows[layer][step]
        cold = {e for e, flag in zip(picks, flags, strict=True) if not flag}
        require(width == w and len(cold) == misses and cold <= counts.keys(), 'flag alignment')
        # All tied experts contribute the same bin. No change to future flags.
        candidates = sorted(cold, key=counts.get, reverse=True)
        blob = size(layer)
        count_window(full if step < CUT else held, width, blob, counts, candidates, pulls(blob, misses))
        if layer == LAYERS - 1:
            step += 1
    require(step == 2*CUT, 'window count')
    for key, counts in held.items():
        full[key].update(counts)
    return full, held


class Census(Work):
    """Observe the original sorted miss list with the policy replay's safeguards."""

    def __init__(self, windows, blob, hist):
        super().__init__(windows, blob)
        self.hist = hist

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width, counts, _ = self.windows[self.t]
        count_window(self.hist, width, self.blob, counts, candidates, planned)


def replay(data):
    headers, windows, _ = read_trace(data)
    full, held = recorded(data, headers, windows)
    test = [layer[CUT:] for layer in windows]
    choices = list(shortlists(test))
    refs = {(r['layer'], r['policy']): r for r in load(LAYERS_CSV)}
    hist = {('all', 'recorded'): full, ('held', 'recorded'): held,
            ('held', 'rank131'): defaultdict(Counter), ('held', 'votes'): defaultdict(Counter)}
    for i, initial in enumerate(headers):
        group = test[i]
        table = fixed_order(windows[i][:CUT], group)

        def rank131(t, e, f, last=None):
            return table[t][e] + 512*f

        votes = ranking(group, (row[i // STRIDE] for row in choices))
        for name, rank in (('rank131', rank131), ('votes', votes)):
            probe = Census(group, size(i), hist['held', name])
            h, p, a = replay_layer(initial, group, size(i), 'lfu', 32, True,
                                   probe=probe, retention=rank, promote=rank)
            rows, host, link, cpu = map(sum, zip(*probe.groups.values()))
            ref = refs[i, name]
            require((host, link) == (h, p) and (len(initial)-1, rows, h, p, a, cpu) ==
                    tuple(ref[k] for k in ('slots', 'rows', 'host', 'pulls', 'admissions', 'cpu_picks')),
                    'policy replay mismatch')
    for scope, policy in VIEWS:
        counts = hist[scope, policy]
        widths = Counter(w for w, _, _ in (windows if scope == 'all' else test)[0])
        for width, n in sorted(widths.items()):
            for blob in FORMATS:
                for lane in LANES:
                    yield record(scope, policy, width, n, blob, lane, counts[width, blob, lane])


def record(scope, policy, width, windows, blob, lane, bins):
    require(1 <= width <= 16 and windows > 0 and
            all(n >= 0 and (not n or 1 <= m <= width) for m, n in bins.items()), 'invalid histogram')

    def passes(cap):
        return sum(n * ((m + cap - 1) // cap) for m, n in bins.items())

    return dict(scope=scope, policy=policy, width=width, windows=windows, rows=width*windows,
                down=FORMATS[blob], blob_bytes=blob, lane=lane, groups=sum(bins.values()),
                picks=passes(1), passes4=passes(4), passes8=passes(8),
                **{key: bins.get(i, 0) for i, key in enumerate(BINS, 1)})


def read_public():
    with OUT.open(newline='') as f:
        return [{k: v if k in ('scope', 'policy', 'down', 'lane') else int(v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


def check(rows):
    """Audit the marginal counts against other public tables without any routes."""
    index = {}
    widths = {'all': {}, 'held': {}}
    for r in rows:
        scope, policy, w, blob, lane = (r[k] for k in ('scope', 'policy', 'width', 'blob_bytes', 'lane'))
        key = scope, policy, w, blob, lane
        require(key not in index and (scope, policy) in VIEWS and blob in FORMATS and lane in LANES,
                'duplicate or unknown stratum')
        count = widths[scope].setdefault(w, r['windows'])
        bins = {i: r[k] for i, k in enumerate(BINS, 1)}
        require(r == record(scope, policy, w, count, blob, lane, bins), 'inconsistent record')
        index[key] = r

    for scope, n, total in (('all', 2*CUT, ROWS), ('held', CUT, 6255)):
        visits = widths[scope]
        require(sum(visits.values()) == n and sum(w*v for w, v in visits.items()) == total, 'row budget')
    require(Counter(widths['held']) <= Counter(widths['all']), 'held widths')
    layers = Counter(size(i) for i in range(LAYERS))
    for scope, policy in VIEWS:
        for w, visits in widths[scope].items():
            for blob in FORMATS:
                keys = [(scope, policy, w, blob, lane) for lane in LANES]
                require(all(k in index for k in keys), 'missing stratum')
                group = [index[k] for k in keys]
                require(sum(r['picks'] for r in group) == 6*w*visits*layers[blob], 'unaccounted picks')
                if scope == 'all':
                    continue
                if policy == 'recorded':
                    require(all(r[b] <= index['all', policy, w, blob, r['lane']][b]
                                for r in group for b in BINS), 'held subset')
                else:
                    base = [index['held', 'recorded', w, blob, lane] for lane in LANES]
                    require(all(sum(r[b] for r in group) == sum(r[b] for r in base)
                                for b in BINS), 'changed multiplicity')
    check_references(rows)


def check_references(rows):
    """Compare the archive, the fixed control and both policy width bands."""
    full = [r for r in rows if r['scope'] == 'all']
    misses = [r for r in full if r['lane'] != 'resident']
    require(sum(r['groups'] for r in full) == 2_398_631 and
            sum(r['n1'] for r in misses) == 1_265_566 and
            sum(r['passes4'] for r in misses) == 1_611_627, 'archived census')
    control = next(check_table())
    blocks = [r for r in load(BLOCKS_CSV) if r['fold'] == 'held']
    with RETENTION.open(newline='') as f:
        fixed = [r for r in csv.DictReader(f) if r['method'] == 'fixed_order']
    for blob, suffix in ((IQ1, 'iq1'), (IQ2, 'iq2')):
        host = [r for r in misses if r['blob_bytes'] == blob]
        require(sum(r['groups'] for r in host) == control['host_' + suffix] and
                sum(r['groups'] for r in host if r['lane'] == 'pulled') == control['pcie_' + suffix],
                'recorded split')
        for policy in ('rank131', 'votes'):
            held = [r for r in rows if r['policy'] == policy and r['blob_bytes'] == blob]
            for label, narrow in (('1-6', True), ('7-16', False)):
                part = [r for r in held if (r['width'] <= 6) == narrow]
                ref = [r for r in blocks if r['policy'] == policy and r['blob'] == blob and r['widths'] == label]
                observed = (sum(r['rows'] for r in part if r['lane'] == 'resident'),
                            sum(r['groups'] for r in part if r['lane'] != 'resident'),
                            sum(r['groups'] for r in part if r['lane'] == 'pulled'),
                            sum(r['picks'] for r in part if r['lane'] == 'cpu'))
                require(observed == tuple(sum(r[k] for r in ref) for k in ('rows', 'host', 'pulls', 'cpu_picks')),
                        'policy width totals')
        control_rows = [r for r in fixed if size(int(r['layer'])) == blob]
        ranked = [r for r in rows if r['policy'] == 'rank131' and r['blob_bytes'] == blob]
        require(sum(r['groups'] for r in ranked if r['lane'] != 'resident') ==
                sum(int(r['host']) for r in control_rows) and
                sum(r['groups'] for r in ranked if r['lane'] == 'pulled') ==
                sum(int(r['pulls']) for r in control_rows), 'fixed control')


def totals(part):
    """Combine strata of a single view. Denominators repeat across formats and lanes."""
    require(len({(r['scope'], r['policy']) for r in part}) == 1, 'mixed views')
    n = sum({r['width']: r['rows'] for r in part}.values())
    result = {k: sum(r[k] for r in part) for k in ('groups', 'n1', 'n2', 'picks', 'passes4', 'passes8')}
    for k in ('groups', 'picks', 'passes4', 'passes8'):
        result[k + '_bytes'] = sum(r[k]*r['blob_bytes'] for r in part)
    return dict(rows=n, **result)


def summary(rows):
    for scope, policy in VIEWS:
        view = [r for r in rows if (r['scope'], r['policy']) == (scope, policy)]
        subsets = {'all': view, '1-6': [r for r in view if r['width'] <= 6],
                   '5-6': [r for r in view if r['width'] in (5, 6)],
                   '7-16': [r for r in view if r['width'] > 6]}
        for fmt in FORMATS.values():
            subsets[fmt] = [r for r in view if r['down'] == fmt]
        for label, part in subsets.items():
            lanes = {lane: [r for r in part if r['lane'] == lane] for lane in LANES}
            lanes['device'] = lanes['resident'] + lanes['pulled']
            lanes['host'] = lanes['cpu'] + lanes['pulled']
            lanes['all'] = part
            for lane, selected in lanes.items():
                t = totals(selected)
                unit = t['rows'] * 1_000_000
                yield dict(scope=scope, policy=policy, subset=label, lane=lane, rows=t['rows'],
                           groups=t['groups'], singletons=t['n1'], two_picks=t['n2'], picks=t['picks'],
                           passes4=t['passes4'], passes8=t['passes8'],
                           picks_per_group=f"{t['picks']/t['groups']:.4f}",
                           once_MB_row=f"{t['groups_bytes']/unit:.6f}",
                           four_MB_row=f"{t['passes4_bytes']/unit:.6f}",
                           eight_MB_row=f"{t['passes8_bytes']/unit:.6f}",
                           per_pick_MB_row=f"{t['picks_bytes']/unit:.6f}",
                           extra_four_MB_row=f"{(t['passes4_bytes']-t['groups_bytes'])/unit:.6f}",
                           extra_eight_MB_row=f"{(t['passes8_bytes']-t['groups_bytes'])/unit:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', nargs='?', type=Path, help='local private route archive (requires NumPy)')
    parser.add_argument('--summary', action='store_true', help='show reuse and logical MB per evaluated row')
    parser.add_argument('--verify', action='store_true', help='compare a fresh replay with the public CSV')
    args = parser.parse_args()
    if args.verify and not args.trace:
        parser.error('--verify requires a private archive')
    rows = list(replay(args.trace.read_bytes())) if args.trace else read_public()
    check(rows)
    if args.verify:
        require(rows == read_public(), 'replay mismatch')
        print('Fresh replay matches the public census.', file=sys.stderr)
        if not args.summary:
            return
    if args.summary:
        rows = list(summary(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError, KeyError, TypeError, struct.error) as error:
        sys.exit(f'Census failed ({type(error).__name__}). Check local input, dependencies and tables.')
