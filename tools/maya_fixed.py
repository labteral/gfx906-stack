#!/usr/bin/env python3
"""Summarize published fixed feeds, or create a paired CSV from three Maya CLI logs."""

import csv
import hashlib
import math
import re
import sys
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / 'docs/data'
WIDTHS = (1, 2, 3, 4, 6, 16)
ARMS = ('left', 'mapped', 'right')
PAIRS = ((0, 2), (0, 1), (2, 1))
FIELDS = 'ms feed_ms read_ms cpu stream lane_ms launch_ms head_ms engram_ms'.split()
V = 129280
N = 96


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    for w in WIDTHS:
        yield 'warm', w
    for b in range(6):
        for i in range(6):
            for kind in (('plan', 'code') if (b+i) % 2 else ('code', 'plan')):
                yield kind + str((i+2*b) % 6), WIDTHS[(i+b) % 6]


def read_log(path, inputs, *, placement=False, windows=False):
    require(not (placement and windows), 'conflicting protocols')
    order = [(name, w) for name, w in schedule() if not placement or w == 1]
    version = '81' if windows else '80' if placement else '79'
    fingerprint = placement or windows
    lines = Path(path).read_text().splitlines()
    require(len(lines) == len(order) * (N+1) + 1 and
            lines[-1] == f'done{version} {len(order)} {len(order)*N}', 'incomplete run')
    it = iter(lines)
    for n, ((name, w), ids) in enumerate(zip(order, inputs, strict=True)):
        p = next(it).split()
        require(len(p) == 13 and p[:4] == ['fixed'+version, str(n), str(w), str(V)], f'header {n}')
        times = dict(zip(FIELDS, map(float, p[4:]), strict=True))
        ms, feed, read, cpu, stream, *other = times.values()
        require(0 < ms < 600000 and feed > 0 and read >= 0 and
                -3e-6 <= ms-feed-read < max(2, .005*ms) and
                all(0 <= t < 600000 for t in other), f'timing {n}')
        require(cpu.is_integer() and stream.is_integer() and min(cpu, stream) >= 0
                and cpu+stream <= 40*6*N, f'counts {n}')
        scores = []
        for i, target in enumerate(ids[2:]):
            p = next(it).split()
            require(len(p) == 7 + int(fingerprint) and
                    p[:4] == ['score'+version, str(n), str(i), str(target)], f'target {n}:{i}')
            top, gap, loss = int(p[4]), float(p[5]), float(p[6])
            require(0 <= top < V and 0 <= gap < 1e6 and 0 <= loss < 1e6, f'score {n}:{i}')
            require(loss <= math.log(V)+1e-5 if top == target else
                    loss+1e-5 >= max(gap, math.log(2)), f'inconsistent score {n}:{i}')
            if fingerprint:
                require(re.fullmatch('[0-9a-f]{16}', p[7]), f'fingerprint {n}:{i}')
                scores.append((top, gap, loss, p[7]))
            else:
                scores.append((top, gap, loss))
        if fingerprint or name != 'warm':
            yield times, scores


def paired(paths):
    data = (DATA / 'maya-fixed-ids.csv').read_bytes()
    require(hashlib.sha256(data).hexdigest() ==
            '67a5745fbb00868b9f653d8992b44966b357646252362b7234655c23f1a997d9', 'input hash')
    inputs = [list(map(int, line.split(b','))) for line in data.splitlines()]
    logs = [read_log(p, inputs) for p in paths]
    for (name, w), *triplet in zip(list(schedule())[6:], *logs, strict=True):
        row = dict(text=name, width=w)
        times, scores = zip(*triplet)
        for arm, t, s in zip(ARMS, times, scores, strict=True):
            row.update({arm+'_'+key: value for key, value in t.items()})
            row[arm+'_nll'] = mean(x[2] for x in s)
        for i, j in PAIRS:
            key = ARMS[i]+'_'+ARMS[j]
            pairs = list(zip(scores[i], scores[j], strict=True))
            gaps = [max(x[1], y[1]) for x, y in pairs if x[0] != y[0]]
            errors = [abs(x[2]-y[2]) for x, y in pairs]
            row[key+'_flips'] = len(gaps)
            row[key+'_max_gap'] = max(gaps, default=0)
            row[key+'_mae'] = mean(errors)
            row[key+'_max_abs'] = max(errors)
        row['mapped_only_flips'] = sum(a[0] == c[0] != b[0] for a, b, c in zip(*scores))
        yield row


def report(label, rows):
    values = [[float(r[arm+'_ms']) for r in rows] for arm in ARMS]
    require(all(0 < x < 600000 for v in values for x in v), 'bad elapsed time')
    a, b, c = [mean(v)/N for v in values]
    wins = sum(y < min(x, z) for x, y, z in zip(*values))
    print(f'{label}: ms/row {a:.5f} {b:.5f} {c:.5f}, control drift {max(a,c)/min(a,c)-1:.2%}, '
          f'row rate gain {min(a,c)/b-1:.2%}, wins {wins}/{len(rows)}')
    print('  mean NLL:', *(f"{mean(float(r[k+'_nll']) for r in rows):.8f}" for k in ARMS))
    for i, j in PAIRS:
        key = ARMS[i]+'_'+ARMS[j]
        flips = sum(int(r[key+'_flips']) for r in rows)
        mae = mean(float(r[key+'_mae']) for r in rows)
        print(f'  {key}: {flips}/{N*len(rows)} top-1 changes, NLL MAE {mae:.8f}')


def main(args):
    if len(args) == 3:
        rows = list(paired(args))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    elif not args:
        with (DATA / 'maya-fixed-mapping.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        require([(r['text'], int(r['width'])) for r in rows] == list(schedule())[6:], 'schedule mismatch')
        report('all', rows)
        for kind in ('code', 'plan'):
            report(kind, [r for r in rows if r['text'].startswith(kind)])
        for w in WIDTHS:
            report(f'T={w}', [r for r in rows if int(r['width']) == w])
    else:
        raise SystemExit('usage: maya_fixed.py [left.log mapped.log right.log]')


if __name__ == '__main__':
    main(sys.argv[1:])
