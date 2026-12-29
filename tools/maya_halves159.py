#!/usr/bin/env python3
"""Compare trunk layers 0-19 with 20-39, in microseconds per sampled layer.

By default emit #114 decode CSV for A1 and B1 separately. Raw shares use
all widths. For each session and subset, give both halves the pooled sample
frequency of widths 1..6. The IQ1 sensitivity assumes the replay format map.

With --log, read one complete #150 session instead. Phase is unreported.
Match observed widths, scheduled pulls and bytes per pull (a format proxy).
Reuse a layer's observed size for zero pulls. Layers without any size match
only each other at zero pulls. Fetch includes host stalls. Neither observer
measures CPU work directly. Sampling and overlap limit interpretation.

Matched exclusions count samples outside common support or the width range.
Under-10 flags refer to either half of a contributing cell. Empty ratios and
shares have zero denominators or are inapplicable. No normalization by width.
"""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys
from typing import NamedTuple

sys.dont_write_bytecode = True
import maya_sample150
import maya_stages
from maya_cache_replay import LAYERS, MIXED

WIDTHS = set(range(1, 7))
FIELDS = (
    'source', 'session', 'phase', 'subset', 'stage', 'comparison', 'width', 'pulls', 'bytes_per_pull',
    'early_layers', 'late_layers', 'early_n', 'late_n', 'early_excluded', 'late_excluded',
    'pooled_weight', 'early_share_pct', 'early_mean_us', 'late_mean_us', 'early_over_late', 'warning',
)


class Sample(NamedTuple):
    layer: int
    width: int
    wait: float
    move: float
    pulls: int = -1
    size: int = 0


def coverage(rows):
    if {r.layer for r in rows} != set(range(LAYERS)):
        raise ValueError('incomplete trunk coverage')


def compare(rows, session, subset, *, observer=False):
    """Standardize over shared cells, with one vote per observed layer event."""
    all_rows = ([], [])
    cells = defaultdict(lambda: ([], []))
    for r in rows:
        side = r.layer // 20
        all_rows[side].append(r)
        if observer or r.width in WIDTHS:
            cells[r.width, r.pulls, r.size][side].append(r)
    shared = {k: cells[k] for k in sorted(cells) if all(cells[k])}
    if not shared or (not observer and {k[0] for k in shared} != WIDTHS):
        raise ValueError('missing common cells')

    matched = tuple([r for pair in shared.values() for r in pair[i]] for i in (0, 1))
    pooled = sum(map(len, matched))
    weights = {k: sum(map(len, pair)) / pooled for k, pair in shared.items()}
    smallest = min(len(side) for pair in shared.values() for side in pair)
    identity = (150, session, 'unreported') if observer else (114, session, 'decode')

    def record(kind, halves, means, key=None, share=None):
        ne, nl = map(len, halves)
        early, late = means
        excluded = (len(all_rows[0]) - ne, len(all_rows[1]) - nl) if kind == 'matched' else ('', '')
        small = smallest if kind == 'matched' else min(ne, nl)
        width, pulls, size = key or ('', '', '')
        return (*identity, subset, stage, kind, width, pulls if observer else '',
                (size or 'unknown') if observer and key else '',
                *[len({r.layer for r in side}) for side in halves], ne, nl, *excluded,
                weights.get(key), share, early, late, early / late if late else None,
                'under_10' if small < 10 else '')

    for stage in ('wait', 'fetch' if observer else 'transfer'):
        def total(side):
            return math.fsum(r.wait if stage == 'wait' else r.move for r in side)

        sums = tuple(map(total, all_rows))
        share = 100 * sums[0] / sum(sums) if sum(sums) else None
        raw = [s / len(side) for s, side in zip(sums, all_rows)]
        yield record('raw', all_rows, raw, share=share)
        means = {k: [total(side) / len(side) for side in pair] for k, pair in shared.items()}
        adjusted = [math.fsum(weights[k] * means[k][i] for k in shared) for i in (0, 1)]
        yield record('matched', matched, adjusted)
        for key, pair in shared.items():
            yield record('cell', pair, means[key], key)


def public():
    if LAYERS != 40 or len(MIXED) != 12 or not MIXED <= set(range(20)):
        raise ValueError('unexpected format map')
    wait, transfer = map(maya_stages.STAGES.index, ('wait', 'transfer'))
    for task, count in (('A1', 852), ('B1', 1368)):
        path = maya_stages.DATA / f'maya-stages-114-{task.lower()}-solo.csv'
        rows = [Sample(layer, width, 1000 * ms[wait], 1000 * ms[transfer])
                for _, layer, width, ms in maya_stages.samples(path)]
        coverage(rows)
        if len(rows) != count:
            raise ValueError('unexpected decode census')
        yield from compare(rows, task, 'all')
        yield from compare([r for r in rows if r.layer not in MIXED], task, 'assumed_iq1')


def capture(lines):
    parsed = maya_sample150.parse(lines)
    coverage(parsed)
    wait, fetch = map(maya_sample150.STAGES.index, ('wait', 'fetch'))
    # parse() requires a consistent positive per-pull size within each layer.
    sizes = {r.layer: r.payload // r.pulls for r in parsed if r.pulls}
    rows = [Sample(r.layer, r.width, 1000 * r.ms[wait], 1000 * r.ms[fetch], r.pulls, sizes.get(r.layer, 0))
            for r in parsed]
    yield from compare(rows, 'single', 'all', observer=True)


def emit(rows, stream):
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(FIELDS)
    for row in rows:
        writer.writerow(f'{v:.9f}' if isinstance(v, float) else v for v in row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--log', type=Path, help='one complete sample150 capture with footer')
    args, extra = parser.parse_known_args(argv)
    if extra:
        parser.error('unexpected arguments')
    try:
        if args.log is None:
            rows = list(public())
        else:
            with args.log.open(encoding='utf-8', errors='replace') as stream:
                rows = list(capture(stream))
    except OSError:
        sys.exit('FAIL  cannot read timing data')
    except (ValueError, KeyError, TypeError, csv.Error, ArithmeticError):
        sys.exit('FAIL  invalid session, missing layer coverage or no common cells')
    if any(row[-1] for row in rows):
        print('WARN  fewer than 10 samples in at least one half of a matched cell', file=sys.stderr)
    emit(rows, sys.stdout)


if __name__ == '__main__':
    main()
