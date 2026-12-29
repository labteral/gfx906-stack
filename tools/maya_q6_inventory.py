"""Count dense Q6_K tensor shapes in the three public 1214 Maya-XS model headers."""
import argparse
import csv
import hashlib
import io
import math
import re
import struct
import urllib.request
from collections import Counter
from pathlib import Path

from maya_anchor135 import DATA, require

REV = '44a69fda788a7faacb54b71e49fdbe35244bcbaa'
BASE = 'https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/resolve/' + REV
STEM = 'Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-'
# Prefixes stop immediately after the final tensor descriptor, before padding and weights.
HEADERS = (
    (5807141, 47592530496, 'ad131148a22353289db056d26b51f154b51e95aeea1c0ec18300ec55735f2df7'),
    (27538, 47886741408, '9c1da00240a84ee50b8ac75e984158ea4a5b9e1d13648837107b637e1a908af1'),
    (11636, 21359426432, '471e61d3d1e49094d5c28d1b7fde2c2ba76e8aeeaa95495821e0ffa8ae02c07e'),
)
OUT = DATA / 'maya-q6-inventory.csv'
FIELDS = ['tensor', 'k', 'n', 'matrices', 'blocks', 'bytes', 'consumer']


def fetch(index, size, total):
    path = f'{BASE}/{STEM}{index:05d}-of-00005.gguf'
    req = urllib.request.Request(path, headers={'Range': f'bytes=0-{size-1}', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(req, timeout=30) as f:
        require(f.status == 206 and f.headers.get('Content-Range') == f'bytes 0-{size-1}/{total}',
                'server did not return the exact GGUF header range')
        return f.read(size)


def descriptors(raw):
    f = io.BytesIO(raw)
    widths = (1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)

    def read(n):
        require(n <= len(raw) - f.tell(), 'short header')
        return f.read(n)

    def u32():
        return struct.unpack('<I', read(4))[0]

    def u64():
        return struct.unpack('<Q', read(8))[0]

    def skip(kind, count=1):
        if kind == 8:
            for _ in range(count):
                read(u64())
        elif kind == 9:
            require(count == 1, 'nested array')
            skip(u32(), u64())
        else:
            read(widths[kind] * count)

    require(read(4) == b'GGUF' and u32() == 3, 'expected GGUF v3')
    tensors, metadata = u64(), u64()
    for _ in range(metadata):
        read(u64())
        skip(u32())
    for _ in range(tensors):
        name = read(u64()).decode()
        shape = tuple(u64() for _ in range(u32()))
        kind = u32()
        u64()  # offset from the start of the data section
        yield name, shape, kind
    require(f.tell() == len(raw), 'unexpected bytes after descriptors')


def inventory(folder):
    names, counts, expert_shapes = set(), Counter(), Counter()
    for i, (size, total, sha) in enumerate(HEADERS, 1):
        raw = (folder / f'{i}.hdr').read_bytes() if folder else fetch(i, size, total)
        require(len(raw) == size and hashlib.sha256(raw).hexdigest() == sha, f'bad header {i}')
        for name, shape, kind in descriptors(raw):
            require(name not in names, 'duplicate tensor')
            names.add(name)
            expert = re.fullmatch(r'blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight', name)
            if expert:
                require(int(expert[1]) < 40, 'unexpected layer')
                expert_shapes[expert[2], tuple(shape), kind] += 1
            if kind == 14:
                k, n = shape
                require(k % 256 == 0, 'partial Q6_K block')
                counts[re.sub(r'^blk\.\d+\.', 'blk.*.', name), k, n] += 1
    require(expert_shapes == {
        ('gate', (5120, 2304, 384), 19): 40, ('up', (5120, 2304, 384), 19): 40,
        ('down', (2304, 5120, 384), 19): 28, ('down', (2304, 5120, 384), 16): 12,
    }, 'unexpected routed expert shapes or formats')
    require(len(names) == 1042, 'missing descriptors')
    for (name, k, n), matrices in sorted(counts.items()):
        blocks = k * n * matrices // 256
        how = 'embedding' if name == 'token_embd.weight' else 'dense'
        yield [name, k, n, matrices, blocks, 210 * blocks, how]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--headers', type=Path, help='local directory with exact 1.hdr, 2.hdr and 3.hdr prefixes')
    source.add_argument('--fetch-headers', action='store_true', help='request only the pinned public prefixes')
    opt = parser.parse_args()
    with OUT.open(newline='') as stream:
        rows = list(csv.reader(stream))
    require(rows[0] == FIELDS and len(rows) == 12, 'unexpected inventory')
    if opt.fetch_headers or opt.headers:
        require(rows[1:] == [list(map(str, r)) for r in inventory(opt.headers)], 'inventory drift')
    counts, totals, seen = Counter(), Counter(), set()
    for name, k, n, matrices, blocks, size, how in rows[1:]:
        require(name not in seen and how == ('embedding' if name == 'token_embd.weight' else 'dense'), 'role')
        seen.add(name)
        require(int(k) % 256 == 0 and math.prod(map(int, (k, n, matrices))) == 256 * int(blocks), 'shape')
        require(int(size) == 210 * int(blocks), 'Q6_K size')
        counts[how] += int(matrices)
        totals[how] += int(size)
    require(counts == {'embedding': 1, 'dense': 329}, 'matrix counts')
    require(totals == {'embedding': 542976000, 'dense': 5893171200}, 'byte totals')
    print('PASS  Maya-XS Q6_K inventory, 329 dense matrices plus the input embedding')


if __name__ == '__main__':
    main()
