#!/usr/bin/env python3
"""Audit rank-131 solo verification windows using only public aggregate CSVs.

The passing A1 and B1 sessions include both spans of timed requests (>=32
generated tokens). Width counts the current token plus the proposals. A
rejected window has one first mismatch, regardless of the remaining suffix.
If every window qualified, each full window could skip one second wait and
each rejected window would waste one early bonus draw. Eligibility and time
are unknown. Lookup includes all lookup paths in the published histogram.

Run without arguments to check the published table, or --csv to regenerate it.
"""
from collections import Counter
import csv
import io
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'data'
OUT = DATA / 'maya-bonus166.csv'
TASKS = {'A1': 4, 'B1': 5}  # turns in the two passing sessions
INPUTS = ('xq134', 'lookup135', 'calibration157', 'draft-trim', 'draft-sources', 'rounds142')
FIELDS = ('task', 'width', 'windows', 'dspark_full', 'dspark_rejected', 'lookup_full',
          'lookup_rejected', 'full', 'rejected', 'full_pct', 'skippable_second_waits_if_all',
          'unused_draws_if_all')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read():
    tables = {}
    for name in INPUTS:
        with (DATA / f'maya-{name}.csv').open(encoding='ascii', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            keys = reader.fieldnames
            require(keys and len(keys) == len(set(keys)), 'bad header')
            tables[name] = list(reader)
            require(all(None not in r and None not in r.values() for r in tables[name]), 'bad row')
    return tables


def numbers(row, *fields):
    require(all(row[k].isascii() and row[k].isdigit() for k in fields), 'invalid count')
    return tuple(int(row[k]) for k in fields)


def check_ledgers(task, tables, totals, hist):
    # A turn's draft sources and the passing session summary use the same cutoff.
    def solo(name):
        return [r for r in tables[name] if r['run'] == '131' and r['arm'] == 'solo']

    sources = solo('draft-sources')
    rounds = solo('rounds142')
    require([r['turn'] for r in sources] == [str(i) for i in range(1, TASKS[task] + 1)]
            and [r['turn'] for r in rounds] == ['0'] + [r['turn'] for r in sources]
            and all(r['quality'] == 'pass' for r in rounds), 'session coverage')
    for source, counts in totals.items():
        base, = [r for r in tables['draft-trim'] if r['source'] == source and r['cutoff'] == '0']
        require(counts == numbers(base, 'offered', 'kept', 'rejections'), 'trim totals')
        for field, expected in zip(('offered', 'kept'), counts[:2]):
            require(sum(numbers(r, source + '_' + field)[0] for r in sources) == expected, 'source totals')

    for field in ('offered', 'kept', 'verified', 'estimated_rounds'):
        total, *parts = [numbers(r, field)[0] for r in rounds]
        require(total == sum(parts), 'turn totals')
        if field in ('offered', 'kept'):
            require(parts == [sum(numbers(r, 'dspark_' + field, 'lookup_' + field)) for r in sources],
                    'turn sources')
    for r in rounds:
        offered, kept, verified, calls = numbers(r, 'offered', 'kept', 'verified', 'estimated_rounds')
        require(kept <= offered and verified == calls + offered, 'round accounting')
    # The histogram omits some target rows. Neither those nor width one had proposals.
    offered, calls = numbers(rounds[0], 'offered', 'estimated_rounds')
    require(sum((w - 1) * n for w, n in hist.items()) == offered
            and calls - sum(hist.values()) == {'A1': 191, 'B1': 142}[task], 'histogram coverage')


def session(task, tables):
    widths = [numbers(r, 'width', 'rounds') for r in tables['xq134']]
    require(sorted(w for w, _ in widths) == list(range(1, 17)), 'width coverage')
    hist = dict(widths)
    offered, reached, kept = Counter(), Counter(), Counter()
    cells = set()
    for r in tables['calibration157']:
        p, d, n, seen, held = numbers(r, 'position', 'decile', 'offered', 'reached', 'kept')
        require((p, d) not in cells and held <= seen <= n and seen > 0, 'calibration counts')
        cells.add((p, d))
        offered[p] += n
        reached[p] += seen
        kept[p] += held
    require(cells == {(p, d) for p in range(1, 6) for d in range(5, 10)}
            and offered[1] == reached[1], 'calibration coverage')

    lookup, matches = Counter(), Counter()
    bins = set()
    lookup_kept = 0
    for r in tables['lookup135']:
        p, k, n = numbers(r, 'offered', 'kept', 'rounds')
        require(1 <= p <= 15 and k <= p and n > 0 and (p, k) not in bins, 'lookup counts')
        bins.add((p, k))
        lookup[p] += n
        lookup_kept += k * n
        if p == k:
            matches[p] += n

    rows = []
    for p in range(1, 16):
        # A held position ends a full window exactly when no successor was reached.
        ds = offered[p] - offered[p + 1]
        df = kept[p] - reached[p + 1]
        lf = matches[p]
        n = hist[p + 1]
        require(0 <= df <= ds and ds + lookup[p] == n and n > 0, 'width or prefix mismatch')
        full = df + lf
        rows.append(dict(zip(FIELDS, (task, p + 1, n, df, ds - df, lf, lookup[p] - lf, full,
                                      n - full, f'{100 * full / n:.2f}', full, n - full))))

    totals = {
        'dspark': (sum(offered.values()), sum(kept.values()), sum(reached.values()) - sum(kept.values())),
        'lookup': (sum(p * n for p, n in lookup.items()), lookup_kept, sum(lookup.values()) - sum(matches.values())),
    }
    check_ledgers(task, tables, totals, hist)
    return rows


def audit(tables):
    return [row for task in TASKS for row in session(task, {
        name: [r for r in records if r['task'] == task] for name, records in tables.items()})]


def serialize(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main(args):
    if args in (['-h'], ['--help']):
        print(__doc__)
        return
    if args not in ([], ['--csv']):
        raise SystemExit('usage: maya_bonus166_counts.py [--csv]')
    rows = audit(read())
    table = serialize(rows)
    if args:
        sys.stdout.write(table)
        return
    require(OUT.read_bytes() == table.encode('ascii'), 'published table differs')
    for task in TASKS:
        group = [r for r in rows if r['task'] == task]
        most = max(group, key=lambda r: r['full'])
        best = max((r for r in group if r['width'] <= 6), key=lambda r: r['full'] / r['windows'])
        print(f"PASS  {task}  {sum(r['full'] for r in group)} full, {sum(r['rejected'] for r in group)} rejected"
              f"  most full at width {most['width']} ({most['full']})"
              f"  highest full share across widths 2-6 at {best['width']} ({best['full_pct']}%)")


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, KeyError, csv.Error):
        sys.exit('Bonus count audit failed. Check the public ledgers and published table.')
