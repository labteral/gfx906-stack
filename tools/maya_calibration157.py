#!/usr/bin/env python3
"""Check historical rank-131 DSpark calibration using public aggregates by default.

--rounds A_TSV B_TSV regenerates the CSV from the two local solo round tables.
The population is the same as maya_draft_trim, including resumed spans of
requests with at least 32 generated tokens. Positions are one-based. Offered
counts every verified draft position, including those past the first mismatch.
Confidence sums, means and kept rates use only reached positions. A positive
gap_pp means the observed kept rate exceeded mean logged confidence.

Decile d covers [d/10, (d+1)/10), with 1 included in the last bin. The logger
rounds to four decimal places. boundary_reached counts reached scores on an
interior decile boundary, where the original policy bin may differ. The table
does not reconstruct any online adjustment, wall time or outcomes for
unverified drafts. Use --csv to print the checked public table.
"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
from maya_draft_trim import DATA, TASKS, require, totals

OUT = DATA / 'maya-calibration157.csv'
# The other public tables constrain the margins but cannot identify within-position swaps.
PUBLIC_SHA = 'fb84482a489f509a1d8964df17083353110666bb7c4ba9b4c7216e299eab51be'
FIELDS = ('task', 'position', 'decile', 'offered', 'reached', 'kept', 'boundary_reached',
          'confidence_sum', 'mean_confidence', 'kept_rate', 'gap_pp')
HEADER = ['# tag', 'position', 'source', 'made', 'verified', 'kept', 'confidences']


def add(cells, offered, kept, scores):
    for i, score in enumerate(scores[:offered]):
        decile = min(9, int(score * 10))
        cell = cells[i + 1, decile]
        cell['offered'] += 1
        if i <= kept:  # Every previous draft held, including at the first mismatch.
            cell['reached'] += 1
            cell['kept'] += int(i < kept)
            cell['boundary_reached'] += int(decile > 0 and score * 10 == decile)
            cell['confidence_sum'] += score


def row(task, position, decile, offered, reached, kept, boundary_reached, confidence_sum):
    require(0 <= kept <= reached <= offered and 0 < reached and 0 <= boundary_reached <= reached, 'counts')
    # Exact bounds in logged units, allowing 1.0000 only in the top bin.
    rest = reached - boundary_reached
    lo = decile * 1000 * reached
    units = confidence_sum * 10000
    require(lo + rest <= units <= lo + rest * (1000 if decile == 9 else 999) and units == int(units),
            'confidence sum outside bin')
    mean = confidence_sum / reached
    rate = Decimal(kept) / reached
    gap = 100 * (kept - confidence_sum) / reached
    return dict(zip(FIELDS, map(str, (task, position, decile, offered, reached, kept, boundary_reached,
                                     f'{confidence_sum:.4f}', f'{mean:.6f}', f'{rate:.6f}', f'{gap:.6f}'))))


def extract(task, path):
    spans, selected, *_ = totals(task)
    cells = defaultdict(Counter)
    counts = Counter()
    with path.open(encoding='ascii', newline='') as f:
        lines = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        require(next(lines, None) == HEADER, 'round header')
        for tag, _, source, made, offered, kept, raw in lines:
            if tag == 'r1':  # excluded warmup
                continue
            require(re.fullmatch(r'r[1-9][0-9]*', tag) and source in ('dspark', 'lookup'), 'round')
            index = int(tag[1:]) - 2
            m, v, k = map(int, (made, offered, kept))
            require(0 <= index < len(spans) and 0 <= k <= v <= m < 16, 'span or width')
            counts[index, 'offered'] += v
            counts[index, 'kept'] += k
            if source != 'dspark' or int(spans[index]['request']) not in selected:
                continue
            values = raw.split(',') if raw != '-' else []
            require(len(values) == m <= 5 and all(re.fullmatch(r'0\.[0-9]{4}|1\.0000', x) for x in values),
                    'invalid confidence')
            add(cells, v, k, list(map(Decimal, values)))
    for i, span in enumerate(spans):
        for key in ('offered', 'kept'):
            require(counts.get((i, key)) == int(span[key]), 'span mismatch')
    return [row(task, p, d, **cells[p, d]) for p, d in sorted(cells)]


def read(name, task):
    with (DATA / name).open(newline='') as f:
        return [r for r in csv.DictReader(f) if r['task'] == task]


def check(data):
    # The two historical tasks have observations in all five upper deciles at positions 1..5.
    keys = [(task, str(p), str(d)) for task in TASKS for p in range(1, 6) for d in range(5, 10)]
    require([(r['task'], r['position'], r['decile']) for r in data] == keys, 'cell coverage')
    for r in data:
        require(r == row(r['task'], *(int(r[k]) for k in FIELDS[1:7]), Decimal(r['confidence_sum'])),
                'derived values')
    for task in TASKS:
        group = [r for r in data if r['task'] == task]
        v, n, k = (sum(int(r[field]) for r in group) for field in ('offered', 'reached', 'kept'))
        ref, = (r for r in read('maya-draft-trim.csv', task) if r['source'] == 'dspark' and r['cutoff'] == '0')
        require((v, k, n - k) == tuple(int(ref[f]) for f in ('offered', 'kept', 'rejections')), 'trim totals')
        # Subtract lookup windows from the width histogram. Width includes one target row.
        widths = read('maya-xq134.csv', task)
        lookup = read('maya-lookup135.csv', task)
        prior_offered = prior_kept = 0
        for p in range(1, 6):
            expected = sum(int(r['rounds']) for r in widths if int(r['width']) > p)
            expected -= sum(int(r['rounds']) for r in lookup if int(r['offered']) >= p)
            at = [r for r in group if int(r['position']) == p]
            offered, reached, kept = (sum(int(r[f]) for r in at) for f in ('offered', 'reached', 'kept'))
            require(offered == expected, 'position count')
            # A kept draft can lack a reached successor only at the end of its window.
            if p == 1:
                require(reached == offered, 'first position')
            else:
                require(0 <= prior_kept - reached <= prior_offered - offered, 'prefix reach')
            prior_offered, prior_kept = offered, kept
        spans, selected, *_ = totals(task)
        for key, count in (('offered', v), ('kept', k)):
            total = sum(int(s[key]) for s in spans if int(s['request']) in selected)
            require(count + sum(int(r[key]) * int(r['rounds']) for r in lookup) == total, 'selected spans')
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    table = buf.getvalue()
    require(hashlib.sha256(table.encode('ascii')).hexdigest() == PUBLIC_SHA, 'historical cells')
    return table


def main(args):
    if args in (['-h'], ['--help']):
        print(__doc__)
        return
    if len(args) == 3 and args[0] == '--rounds':
        data = [r for task, path in zip(TASKS, args[1:]) for r in extract(task, Path(path))]
    elif args in ([], ['--csv']):
        with OUT.open(newline='') as f:
            reader = csv.DictReader(f, strict=True)
            require(reader.fieldnames == list(FIELDS), 'table header')
            data = list(reader)
    else:
        raise SystemExit('usage: maya_calibration157.py [--csv | --rounds A_TSV B_TSV]')
    table = check(data)
    if args:
        sys.stdout.write(table)
    else:
        print('PASS  131 solo DSpark calibration, 50 position and confidence cells')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError, csv.Error):
        # Never echo paths, input rows or conversion exceptions.
        sys.exit('Calibration check failed. Check input order, counts and confidence fields.')
