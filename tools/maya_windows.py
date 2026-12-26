#!/usr/bin/env python3
"""Check Maya's published pull plans and fixed-window fingerprints, not generated tokens."""

import csv
import struct
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from maya_fixed import DATA, N, WIDTHS, read_log, require, schedule
from maya_placement import LAYERS, sha

ARMS = dict(left=False, mapped=True, repeat=True, right=False)
COSTS = {6912000: (288, 120, 806, 699, 19), 7649280: (314, 144, 871, 811, 18)}


@lru_cache(None)
def count(n, blob):
    cpu, start, pull, request, gpu = COSTS[blob]

    def cost(s):
        return max(start + cpu*(n-s) if n > s else 0, request + pull*s if s else 0) + gpu*s

    return min(range(min(n, 16)+1), key=cost)


def verify(picks, flags, blob, mask, mapped, cpu, stream, ent, direct):
    misses = [j for j, hit in enumerate(flags) if not hit]
    if len(picks) == 6:
        n = int(len(misses) >= 5)
        expected = 1 << misses[0] if n else 0
        slots = (-1,)*6
        assigned = n
    else:
        freq = Counter(picks[j] for j in misses)
        n = count(len(freq), blob)
        order = sorted(freq, key=lambda e: (-freq[e], e))[:n]
        table = {e: i for i, e in enumerate(order)}
        expected = (1 << n)-1
        slots = tuple(table.get(e, -1) for e in picks)
        assigned = sum(freq[e] for e in order)
    require((mask, mapped, cpu, stream, ent) ==
            (expected, expected if direct else 0, len(misses)-assigned, n, slots), 'pull plan')
    return assigned


def routes(data, direct):
    residents, sizes = [], {}
    pos = seq = disabled = 0
    for layer in range(LAYERS):
        tag, index, n = struct.unpack_from('<3i', data, pos)
        require((tag, index) == (80, layer) and 0 <= n <= 384, 'resident header')
        ids = struct.unpack_from(f'<{n}i', data, pos+12)
        require(list(ids) == sorted(set(ids)) and all(0 <= e < 384 for e in ids), 'resident IDs')
        residents.append(set(ids))
        pos += 12 + 4*n
    header = sha(data[:pos])
    for _, width in schedule():
        h = width*6
        record = struct.Struct(f'<4i{h}i{h}B8I{h}b')
        raw, plans = bytearray(), bytearray()
        cpu = stream = mapped = assigned = logical = first_off = 0
        for i in range(LAYERS*N//width):
            layer = i % LAYERS
            z = record.unpack_from(data, pos)
            raw.extend(data[pos:pos+16+5*h])
            pos += record.size
            seq += 1
            require(z[:4] == (82, layer, width, 6), f'record {seq}')
            picks, flags = z[4:4+h], z[4+h:4+2*h]
            a, published, blob, mask, mat, nc, ns, off = z[4+2*h:-h]
            ent = z[-h:]
            require(all(0 <= e < 384 for e in picks) and
                    all(len(set(picks[j:j+6])) == 6 for j in range(0, h, 6)), 'picks')
            require(flags == tuple(int(e in residents[layer]) for e in picks), 'residency')
            require(seq == a == published and blob in COSTS and sizes.setdefault(layer, blob) == blob,
                    'sequence or format')
            require(disabled <= off <= 1, 'completion polling state')
            if off > disabled:
                first_off = seq
                disabled = off
            assigned += verify(picks, flags, blob, mask, mat, nc, ns, ent, direct)
            plans.extend(struct.pack(f'<II{h}b', blob, mask, *ent))
            cpu += nc
            stream += ns
            mapped += mat.bit_count()
            logical += ns*blob
        yield dict(cpu=cpu, stream=stream, mapped=mapped, assigned=assigned, logical=logical,
                   first_off=first_off, header_sha=header, route_sha=sha(raw), plan_sha=sha(plans))
    require(pos == len(data) and seq == 115440 and set(sizes.values()) == set(COSTS), 'trace size/formats')


def collect(paths):
    data = (DATA / 'maya-fixed-ids.csv').read_bytes()
    require(sha(data) == '67a5745fbb00868b9f653d8992b44966b357646252362b7234655c23f1a997d9', 'inputs')
    ids = [list(map(int, line.split(b','))) for line in data.splitlines()]
    headers, reference = set(), {}
    for (arm, direct), path in zip(ARMS.items(), paths, strict=True):
        scores = read_log(path / 'scores', ids, windows=True)
        trace = routes((path / 'route.bin').read_bytes(), direct)
        for key, (times, s), r in zip(schedule(), scores, trace, strict=True):
            headers.add(r['header_sha'])
            require(len(headers) == 1 and all(r[k] == times[k] for k in ('cpu', 'stream')), 'header/counters')
            pairs = list(zip(reference.setdefault(key, s), s, strict=True))
            yield dict(arm=arm, text=key[0], width=key[1], **times, nll=mean(x[2] for x in s),
                       fingerprints=sum(a[3] != b[3] for a, b in pairs),
                       triples=sum(a[:3] != b[:3] for a, b in pairs), flips=sum(a[0] != b[0] for a, b in pairs),
                       fp_sha=sha(b''.join(bytes.fromhex(x[3]) for x in s))) | r


def report(rows):
    require([(r['arm'], r['text'], int(r['width'])) for r in rows] ==
            [(arm, *key) for arm in ARMS for key in schedule()], 'schedule')
    blocks = [rows[i:i+78] for i in range(0, len(rows), 78)]
    for field in ('header_sha', 'route_sha', 'plan_sha', 'fp_sha'):
        print(field, 'unequal sequences including warm-up:',
              sum(len({r[field] for r in group}) != 1 for group in zip(*blocks, strict=True)))
    for kind in ('', 'code', 'plan'):
        for width in (0, *WIDTHS):
            group = [r for r in rows if r['text'] != 'warm' and r['text'].startswith(kind)
                     and (not width or int(r['width']) == width)]
            times = [[float(r['ms'])/N for r in group if r['arm'] == arm] for arm in ARMS]
            require(all(0 < x < 600000/N for series in times for x in series), 'time')
            a, b, c, d = map(mean, times)
            wins = sum(max(y, z) < min(x, w) for x, y, z, w in zip(*times, strict=True))
            print(kind or 'all', width or '*', 'ms/row', *(f'{mean(t):.4f}' for t in times),
                  'median', *(f'{median(t):.4f}' for t in times), f'rate {min(a,d)/max(b,c)-1:+.2%}',
                  f'drift {max(a,d)/min(a,d)-1:.2%} {max(b,c)/min(b,c)-1:.2%}', f'wins {wins}/{len(times[0])}')


if __name__ == '__main__':
    if len(sys.argv) == 5:
        rows = list(collect(map(Path, sys.argv[1:])))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    elif len(sys.argv) == 1:
        with (DATA / 'maya-windows.csv').open(newline='') as f:
            report(list(csv.DictReader(f)))
    else:
        raise SystemExit('usage: maya_windows.py [left_dir mapped_dir repeat_dir right_dir]')
