"""Separate session speed, matched request gains and a fixed-round draft budget."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median
import sys

from maya_rounds142 import (DATA, KEYS, audit, bracket, matched, measure, requests,
                            require, selected, serialize)

REPORT = DATA / 'maya-requests164.csv'
TARGET = 30


def percentile10(values):
    """Empirical nearest rank. Very small groups often return the minimum."""
    return sorted(values)[(len(values) - 1) // 10]


def records(directory, key):
    """One entry per timed request. Charge a continuation to its own request."""
    run, task, arm = key
    rows = requests(directory / 'maya-resume.csv')[key]
    missed = Counter()
    for r in selected(directory, key, 'maya-decode.csv'):
        missed[int(r['request'])] += int(r['offered']) - int(r['kept'])
    path = directory / f'maya-power-{run}-{task.lower()}-{arm}.csv'
    _, _, _, power = matched(path)
    require(len(rows) == len(power), 'incomplete request coverage')
    for r, (idx, _, seconds, _, joules, streamed) in zip(rows, power):
        n, rate = measure(r)
        require(n == streamed + 1 and r['request'] == idx, 'request windows changed')
        if n < 32:
            continue
        require(missed[idx] >= 0 and math.isfinite(rate) and rate > 0 and seconds > 0, 'bad request')
        yield dict(request=idx, turn=r['turn'], tokens=n, engine=rate, duration=n / rate,
                   client=streamed / seconds, client_s=seconds, joules=joules, rejected=missed[idx])


def summary(g, items):
    """Hold verified rows, effective engine time and boundary terms fixed."""
    xs = [r for r in items if not g['turn'] or r['turn'] == g['turn']]
    rates = [r['engine'] for r in xs]
    n = sum(r['tokens'] for r in xs)
    seconds = sum(r['duration'] for r in xs)
    streamed = n - len(xs)
    extra = sum(r['rejected'] for r in xs)
    require(n == g['tokens'] and len(xs) == g['timed'] and extra == g['offered'] - g['kept']
            and sum(v >= TARGET for v in rates) == g['requests_at30'], 'request accounting drift')
    require(math.isclose(n / seconds, g['engine_tps']) and
            math.isclose(streamed / sum(r['client_s'] for r in xs), g['client_tps']) and
            math.isclose(sum(r['joules'] for r in xs) / streamed, g['gpu_j_per_streamed_token']),
            'engine, client or sensor totals drifted')
    out = {k: g[k] for k in ('run', 'task', 'arm', 'quality', 'turn', 'requests', 'timed', 'tokens',
                             'engine_tps', 'client_tps', 'requests_at30')}
    out.update(median_engine_tps=median(rates), p10_engine_tps=percentile10(rates),
               min_engine_tps=min(rates), median_client_tps=median(r['client'] for r in xs),
               median_ttft_s=g['median_ttft_s'], gpu_j_per_streamed_token=g['gpu_j_per_streamed_token'],
               task_s=g['task_s'], effective_s=seconds, rejected=extra,
               boundary_tokens=n - g['estimated_rounds'] - g['kept'])
    # An unreviewed or failed session remains visible but gets no target projection.
    valid = g['quality'] == 'pass'
    projected = [(r['tokens'] + r['rejected']) / r['duration'] for r in xs]
    out.update(fixed_round_tps=(n + extra) / seconds if valid else '',
               fixed_round_median=median(projected) if valid else '',
               fixed_round_at30=sum(v >= TARGET for v in projected) if valid else '',
               cut_pct=100 * max(0, 1 - n / (TARGET * seconds)) if valid else '',
               fixed_round_cut_pct=100 * max(0, 1 - (n + extra) / (TARGET * seconds)) if valid else '',
               each_cut_s=sum(max(0, r['duration'] - r['tokens'] / TARGET) for r in xs) if valid else '',
               fixed_each_cut_s=sum(max(0, r['duration'] - (r['tokens'] + r['rejected']) / TARGET)
                                    for r in xs) if valid else '')
    return out


def describe(directory, key):
    groups = list(audit(directory, key))
    items = list(records(directory, key))
    return [summary(g, items) for g in groups]


def compare_rows(control, trial, key):
    """Use one paired ratio per timed request. Never pair separate tool paths by turn alone."""
    ids = lambda rows: [(r['request'], r['turn'], r['tokens']) for r in rows]
    require(control and ids(control) == ids(trial), 'mismatched timed requests')
    changes = []
    for a, b in zip(control, trial):
        require(all(math.isfinite(v) and v > 0 for v in (a[key], b[key])), 'invalid paired rate')
        changes.append(100 * (b[key] / a[key] - 1))
    return median(changes), percentile10(changes), sum(d > 0 for d in changes)


def compare(directory, keys):
    groups = [list(audit(directory, k)) for k in keys]
    comparisons = list(bracket(groups, directory))
    require(all(r['matching_counts'] for r in comparisons),
            'unequal request or draft counts, use maya_rounds142.py for unpaired session totals')
    samples = [list(records(directory, k)) for k in keys]
    for g, items in zip(groups, samples):
        summary(g[0], items)
    for result, control in zip(comparisons, (samples[0], samples[2])):
        result['paired'] = len(samples[1])
        for k in ('engine', 'client'):
            mid, low, wins = compare_rows(control, samples[1], k)
            result[f'{k}_paired_median_pct'] = mid
            result[f'{k}_paired_p10_pct'] = low
            result[f'{k}_paired_wins'] = wins
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--csv', action='store_true', help='emit the reference table')
    mode.add_argument('--session', nargs=3, metavar=('RUN', 'TASK', 'ARM'))
    mode.add_argument('--compare', nargs=3, metavar=('BEFORE', 'TRIAL', 'AFTER'),
                      help='three distinct RUN/TASK/ARM labels from a serial matched test')
    opt = parser.parse_args()
    if opt.compare:
        keys = [tuple(k.split('/')) for k in opt.compare]
        require(all(len(k) == 3 for k in keys), 'use RUN/TASK/ARM')
        rows = serialize(compare(opt.data, keys))
    elif opt.session:
        rows = serialize(describe(opt.data, tuple(opt.session)))
    else:
        rows = serialize(r for k in KEYS for r in describe(opt.data, k))
        if not opt.csv:
            with REPORT.open() as stream:
                require(list(csv.DictReader(stream)) == rows, 'stale request budget')
            print('PASS  three serial sessions, request distributions and fixed-round budgets')
            return
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, ZeroDivisionError) as exc:
        sys.exit(f'FAIL  {exc}')
