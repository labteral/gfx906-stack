#!/usr/bin/env python3
"""Audit single-row Maya route traces and compare score fingerprints to the first mapped run."""

import csv
import hashlib
import struct
import sys
from pathlib import Path
from statistics import mean, median

from maya_fixed import DATA, N, read_log, require, schedule

DEFAULT = '0001112'
ARMS = dict(left=DEFAULT, mapped=DEFAULT, few='0000011', repeat=DEFAULT, right=DEFAULT)
NAMES = [name for name, width in schedule() if width == 1]
LAYERS = 40
RECORD = struct.Struct('<10i6B')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_routes(data, policy):
    slots, pos = [], 0
    for layer in range(LAYERS):
        tag, index, n = struct.unpack_from('<3i', data, pos)
        require((tag, index) == (80, layer) and 0 <= n <= 384, 'resident header')
        ids = struct.unpack_from(f'<{n}i', data, pos+12)
        require(list(ids) == sorted(set(ids)) and all(0 <= e < 384 for e in ids), 'resident IDs')
        slots.append(set(ids))
        pos += 12 + 4*n
    size = LAYERS * N * RECORD.size
    require(len(data)-pos == len(NAMES)*size, 'trace size')
    header = sha(data[:pos])
    for name in NAMES:
        chunk = data[pos:pos+size]
        pos += size
        cpu = stream = 0
        masks = bytearray()
        for i, record in enumerate(RECORD.iter_unpack(chunk)):
            layer = i % LAYERS
            require(record[:4] == (82, layer, 1, 6), f'record {name}:{i}')
            picks, flags = record[4:10], record[10:]
            require(len(set(picks)) == 6 and all(0 <= e < 384 for e in picks), 'picks')
            require(tuple(int(e in slots[layer]) for e in picks) == flags, 'residency changed')
            misses = [j for j, hit in enumerate(flags) if not hit]
            count = int(policy[len(misses)])
            stream += count
            cpu += len(misses)-count
            masks.append(sum(1 << j for j in misses[:count]))
        yield header, chunk, sha(masks), cpu, stream


def compare(scores, ref, chunk, baseline):
    pairs = list(zip(scores, ref, strict=True))
    changes = [max(a[1], b[1]) for a, b in pairs if a[0] != b[0]]
    errors = [abs(a[2]-b[2]) for a, b in pairs]
    diff = set()
    sets = 0
    for i, (a, b) in enumerate(zip(RECORD.iter_unpack(chunk), RECORD.iter_unpack(baseline), strict=True)):
        if a != b:
            diff.add(i)
            sets += set(a[4:10]) != set(b[4:10])
    return dict(records=len(diff), sets=sets, route_rows=len({i//LAYERS for i in diff}),
                fingerprints=sum(a[3] != b[3] for a, b in pairs),
                triples=sum(a[:3] != b[:3] for a, b in pairs), flips=len(changes),
                max_gap=max(changes, default=0), mae=mean(errors), max_abs=max(errors))


def collect(paths):
    lines = (DATA / 'maya-fixed-ids.csv').read_bytes().splitlines(keepends=True)
    selected = [line for line in lines if line.startswith(b'1,')]
    require(sha(b''.join(selected)) == '447a9541a4c975860ecd69515e7c9be171241db19be92f0d7a3f9c7ac27cc4ef',
            'wrong single-row inputs')
    inputs = [list(map(int, line.split(b','))) for line in selected]
    logs = {}
    headers = set()
    for (arm, policy), path in zip(ARMS.items(), paths, strict=True):
        trace = read_routes((path / 'route.bin').read_bytes(), policy)
        scores = read_log(path / 'scores', inputs, placement=True)
        logs[arm] = list(zip(scores, trace, strict=True))
    for arm, log in logs.items():
        for name, ((t, s), (header, chunk, mask, cpu, stream)), ref in zip(NAMES, log, logs['mapped'], strict=True):
            headers.add(header)
            require(len(headers) == 1, 'different initial resident lists')
            require((cpu, stream) == (t['cpu'], t['stream']), f'counter mismatch {arm}:{name}')
            fp = b''.join(bytes.fromhex(r[3]) for r in s)
            delta = compare(s, ref[0][1], chunk, ref[1][1])
            yield dict(arm=arm, text=name, policy=ARMS[arm], **t, nll=mean(r[2] for r in s), **delta,
                       header_sha=header, route_sha=sha(chunk), mask_sha=mask, fp_sha=sha(fp))


def report(rows):
    require([(r['arm'], r['text'], r['policy']) for r in rows] ==
            [(a, n, p) for a, p in ARMS.items() for n in NAMES], 'wrong schedule')
    for kind in ('', 'code', 'plan'):
        print(kind or 'all', '(changes vs mapped; warm-up excluded)')
        series = {}
        for arm in ARMS:
            group = [r for r in rows if r['arm'] == arm and r['text'] != 'warm' and r['text'].startswith(kind)]
            t = [float(r['ms'])/N for r in group]
            require(all(0 < ms < 600000/N for ms in t), 'bad time')
            series[arm] = t
            print(f'  {arm}: ms/row {mean(t):.5f} median {median(t):.5f}',
                  *(f'{k}={sum(int(r[k]) for r in group)}' for k in
                    ('records', 'sets', 'route_rows', 'fingerprints', 'triples', 'flips')))
        a, b, c, d, e = map(mean, series.values())
        wins = sum(max(y, w) < min(x, v) for x, y, _, w, v in zip(*series.values(), strict=True))
        few = sum(z < min(y, w) for _, y, z, w, _ in zip(*series.values(), strict=True))
        print(f'  staged drift {max(a,e)/min(a,e)-1:.2%}, mapped drift {max(b,d)/min(b,d)-1:.2%}, '
              f'slower mapped vs faster staged (row rate) {min(a,e)/max(b,d)-1:+.2%}, '
              f'few vs faster mapped {min(b,d)/c-1:+.2%}')
        print(f'  both mapped beat both staged {wins}/{len(t)}, few beats both mapped {few}/{len(t)}')


if __name__ == '__main__':
    if len(sys.argv) == 6:
        rows = list(collect(map(Path, sys.argv[1:])))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    elif len(sys.argv) == 1:
        with (DATA / 'maya-placement.csv').open(newline='') as f:
            report(list(csv.DictReader(f)))
    else:
        raise SystemExit('usage: maya_placement.py [left_dir mapped_dir few_dir repeat_dir right_dir]')
