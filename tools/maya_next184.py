#!/usr/bin/env python3
"""Check next-layer predictions against scheduled pulls. Never reads or emits route IDs."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require

HERE = Path(__file__).resolve().parent
ROW = re.compile(r'next184(?: [0-9]{1,14}){8}')
END = re.compile(r'ds4: next184 on=([01]) samples=([0-9]{1,14}) dropped=([0-9]{1,14})')
NAMES = ('no candidate', 'multiple rows', 'single rank 1', 'single rank 2-6')


def parse(lines, enabled=True):
    end = None
    data = {}
    for raw in lines:
        if 'next184' not in raw:
            continue
        line = raw.rstrip('\r\n')
        if not (line.startswith('ds4: next184') or line.startswith('next184')):
            require('next184 ' not in line, 'damaged diagnostic')
            continue
        require(end is None, 'duplicate session or output after end')
        m = END.fullmatch(line)
        if m:
            active, end, dropped = map(int, m.groups())
            require(active == int(enabled) and not dropped, 'wrong mode or missing layer observations')
            continue
        require(ROW.fullmatch(line), 'invalid prediction row')
        layer, width, bucket, visits, pulls, raw_hits, used, paid = map(int, line.split()[1:])
        key = layer, width, bucket
        require(key not in data and 1 <= layer <= 39 and 1 <= width <= 16 and
                0 <= bucket <= 3 and visits and (bucket != 1 or width > 1), 'invalid cell')
        require(paid <= used <= visits and paid <= raw_hits <= pulls <= visits * min(6*width, 16)
                and (bucket or not used), 'impossible prediction counts')
        data[key] = Counter(visits=visits, pulls=pulls, raw=raw_hits, used=used, paid=paid,
                            offered=visits if bucket else 0)
    require(end is not None and end == sum(v['visits'] for v in data.values()), 'missing or incorrect total')
    require(bool(data) == bool(enabled), 'no active data or nonempty control')
    return data


def partitions(data, group):
    total = sum(data.values(), Counter())
    result = defaultdict(Counter)
    for (layer, width, bucket), values in sorted(data.items()):
        key = {'layer': layer, 'width': width, 'candidate': NAMES[bucket]}[group]
        result[key].update(values)
    require(sum(result.values(), Counter()) == total, 'group totals')
    return [('all', total), *sorted(result.items())]


def report(data, group):
    def ratio(a, b):
        return f'{100*a/b:.2f}%' if b else '-'

    print(f'{group:16s} visits pulls top6_overlap candidates routed on_plan unused precision coverage')
    for key, row in partitions(data, group):
        n, p, raw, k, used, paid = (row[x] for x in ('visits', 'pulls', 'raw', 'offered', 'used', 'paid'))
        print(f'{str(key):16s}', n, p, raw, k, used, paid, k-paid, ratio(paid,k), ratio(paid,p))


def test(sanitize):
    flags = ['-std=c++20', '-O2', '-Werror', '-Wall', '-Wextra']
    if sanitize:
        flags.extend(['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'])
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td)/'test'
        sp.run([os.environ.get('CXX', 'c++'), *flags, HERE/'maya_next184.cpp', '-o', exe], check=True)
        run = sp.run([exe], check=True, stderr=sp.PIPE, text=True)
    data = parse(run.stderr.splitlines())
    for name in ('layer', 'width', 'candidate'):
        require(partitions(data, name)[0][1]['visits'] == 9984, 'test count')
    good = ['next184 7 3 2 2 4 3 2 1', 'ds4: next184 on=1 samples=2 dropped=0']
    inactive = ['ds4: next184 on=0 samples=0 dropped=0']
    require(parse(good)[7, 3, 2]['paid'] == 1 and not parse(inactive, False), 'positive log case')
    for rows in ([], inactive, good * 2, good[:1], good[1:], [good[0], *good], ['prefix ' + good[0], good[1]],
                 [good[0], good[1][:-1] + '1'], [good[0].replace('3 2 2', '1 1 2'), good[1]],
                 [good[0].replace('3 2 2', '3 0 2'), good[1]], [good[0][:-1] + '3', good[1]],
                 [good[0], good[1].replace('samples=2', 'samples=3')]):
        try:
            parse(rows)
        except ValueError:
            continue
        raise AssertionError('bad audit accepted')
    print('PASS  next184 observer, 9984 synthetic predictions, 12 invalid requests and log checks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path)
    parser.add_argument('--group', choices=('width', 'layer', 'candidate'), default='candidate')
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    require(not (args.control and not args.log or args.log and args.sanitize), 'invalid test mode')
    if not args.log:
        test(args.sanitize)
        return
    with args.log.open(errors='replace') as f:
        data = parse(f, not args.control)
    if args.control:
        print('PASS  next184 off')
    else:
        report(data, args.group)


if __name__ == '__main__':
    main()
