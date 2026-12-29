#!/usr/bin/env python3
"""Replay pinned Qwen4 suffix proposals on public code using CPU only."""
import argparse
from collections import Counter, defaultdict
import csv
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import PIN as MAYA, blob
from qwen4_hip_build import PIN
from qwen4_offline import ROOT, TOOLS, require

TOKENIZER = 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
REPORT = ROOT / 'docs/data/qwen4-suffix181.csv'
KINDS = ('copy', 'edit', 'json', 'diff', 'continuation')
WIDTHS = (4, 8, 16, 32, 64)
FIELDS = ('tokens', 'rounds', 'offered', 'kept', 'json', 'diff', 'rows',
          'rounds_lower', 'rounds_higher', 'rows_lower', 'rows_higher')


def tokenizer_bytes(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TOKENIZER, 'expected the pinned Qwen4 Strata tokenizer')
    return raw


def expand(raw, directory):
    model = json.loads(raw)['model']
    vocab, merges = model['vocab'], model['merges']
    require(model['type'] == 'BPE' and model['ignore_merges'] and
            sorted(vocab.values()) == list(range(248044)) and len(merges) == 247587, 'BPE layout')
    for merge in merges:
        a, b = merge.split(' ')
        require(a in vocab and b in vocab and a + b in vocab, 'unknown merge')
    directory.mkdir(mode=0o700)  # exclusive, never modify an existing tokenizer
    (directory / 'tokenizer.json').write_bytes(raw)
    (directory / 'vocab.json').write_bytes(json.dumps(vocab, ensure_ascii=False).encode())
    (directory / 'merges.txt').write_bytes(('#version: 0.2\n' + '\n'.join(merges) + '\n').encode())


def restore(repo, work):
    for name in ('suffix_drafter.cpp', 'suffix_drafter_test.cpp', 'pack_bpe_codec.cpp',
                 'pack_bpe_unicode.inc', 'suffix_drafter.hpp', 'pack_bpe_codec.hpp'):
        folder = 'include/strata/spec' if name.endswith('.hpp') else 'src/spec'
        path = work / 'engine' / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sp.check_output(['git', '-C', repo, 'show', f'{PIN}:engine/{folder}/{name}']))


def compile_host(work, sanitize=False):
    flags = [os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-Iengine/include', '-pthread']
    if sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    objects = ['suffix_drafter.o', 'pack_bpe_codec.o']
    for obj in objects:
        sp.run([*flags, '-c', 'engine/src/spec/' + obj[:-2] + '.cpp', '-o', obj], cwd=work, check=True)
    for name, src in [('tests', 'engine/src/spec/suffix_drafter_test.cpp'),
                      ('replay', TOOLS / 'qwen4_suffix181.cpp')]:
        sp.run([*flags, src, *objects, '-o', name], cwd=work, check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
    sp.run(['./tests'], cwd=work, env=env, check=True, stdout=sp.DEVNULL)
    return env


def corpus(repo):
    rows = sp.check_output(['git', '-C', repo, 'ls-tree', '-l', MAYA + ':tools'], text=True)
    for row in rows.splitlines():
        info, name = row.split('\t', 1)
        if not name.endswith('.py') or not 4096 <= int(info.split()[-1]) <= 16384:
            continue
        a = blob(repo, 'tools/' + name).decode()
        word, _ = Counter(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]{5,}\b', a)).most_common(1)[0]
        b = re.sub(r'\b' + word + r'\b', word + '_edited', a)
        prompt = 'Source file:\n' + a + '\n\nOutput:\n'
        yield 'copy', prompt, a
        yield 'edit', prompt, b
        yield 'json', prompt, json.dumps({'content': b}, ensure_ascii=False, separators=(',', ':'))
        lines = a.splitlines(True)
        yield 'diff', prompt, ''.join(difflib.unified_diff(
            lines, b.splitlines(True), fromfile='a/source.py', tofile='b/source.py', n=3))
        half = len(lines) // 2
        yield 'continuation', ''.join(lines[:half]), ''.join(lines[half:])


def encode(repo, path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    # Treat spellings of role delimiters inside Python source as ordinary code.
    tok.encode_special_tokens = True
    data = io.BytesIO()
    for kind, a, b in corpus(repo):
        data.write((kind + '\n').encode())
        for text in (a, b):
            ids = tok.encode(text, add_special_tokens=False).ids
            require(tok.decode(ids, skip_special_tokens=False) == text, 'tokenizer round trip')
            raw = text.encode()
            data.write((str(len(ids)) + ' ' + ' '.join(map(str, ids)) + ' ' + str(len(raw)) + '\n').encode())
            data.write(raw + b'\n')
    return data.getvalue()


def keys():
    return [(kind, w, v, s) for kind in KINDS for w in WIDTHS for v in (1, 2) for s in (0, 1)]


def collect(result):
    sums = defaultdict(Counter)
    count = Counter()
    control = {}
    for line in result.decode().splitlines():
        kind, *vals = line.split()
        width, v2, shadow, n, rounds, offered, kept, js, diff = map(int, vals)
        key = (kind, width, v2 + 1, shadow)
        rows = rounds + offered
        if not v2 and not shadow:
            control[kind, width] = (n, rounds, rows)
        ref_n, ref_rounds, ref_rows = control[kind, width]
        require(ref_n == n and n == rounds + kept and 0 <= kept <= offered <= rounds * (width - 1),
                'invalid file counters')
        count[key] += 1
        sums[key].update(dict(zip(FIELDS, (n, rounds, offered, kept, js, diff, rows,
                                           rounds < ref_rounds, rounds > ref_rounds,
                                           rows < ref_rows, rows > ref_rows))))
    require(count == Counter({key: 95 for key in keys()}), 'unexpected file count')
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['kind', 'width', 'version', 'shadow', 'files', *FIELDS])
    for key in keys():
        writer.writerow([*key, count[key], *(sums[key][f] for f in FIELDS)])
    return buf.getvalue()


def validate(data):
    reader = csv.reader(io.StringIO(data))
    require(next(reader) == ['kind', 'width', 'version', 'shadow', 'files', *FIELDS], 'header')
    found = []
    tokens = {}
    for kind, *values in reader:
        width, v, shadow, files, n, rounds, offered, kept, js, diff, rows, lo, hi, rlo, rhi = map(int, values)
        found.append((kind, width, v, shadow))
        require(files == 95 and tokens.setdefault(kind, n) == n and rounds >= files and
                0 <= kept <= offered <= rounds * (width - 1) and rounds + kept == n and
                rows == rounds + offered and min(js, diff, lo, hi, rlo, rhi) >= 0 and
                js + diff <= shadow * rounds and max(lo + hi, rlo + rhi) <= files and
                (v != 1 or shadow or lo + hi + rlo + rhi == 0), 'inconsistent totals')
    require(found == keys(), 'missing or duplicated configuration')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--prepare', type=Path, help='create a new standalone directory outside the repository')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--csv', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        require(args.tokenizer and not any((args.strata, args.maya, args.sanitize, args.csv)),
                'use --prepare with --tokenizer only')
        require(ROOT not in args.prepare.resolve().parents and args.prepare.resolve() != ROOT,
                'choose a new path outside the source tree')
        expand(tokenizer_bytes(args.tokenizer), args.prepare)
        return
    require(bool(args.maya) == bool(args.tokenizer) and (args.strata or not (args.sanitize or args.maya))
            and (not args.csv or args.maya), 'replay requires --strata, --maya and --tokenizer')
    if not args.csv:
        validate(REPORT.read_text())
    if args.strata:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            restore(args.strata, work)
            env = compile_host(work, args.sanitize)
            if args.maya:
                raw = tokenizer_bytes(args.tokenizer)
                (work / 'original').mkdir()
                (work / 'original/tokenizer.json').write_bytes(raw)
                expand(raw, work / 'expanded')
                result = sp.check_output(['./replay', 'original', 'expanded'], cwd=work, env=env,
                                         input=encode(args.maya, work / 'original/tokenizer.json'))
                data = collect(result)
                validate(data)
                if args.csv:
                    sys.stdout.write(data)
                    return
                require(data == REPORT.read_text(), 'replay differs from published aggregate')
    print('Qwen4 suffix 181 OK', 'replay' if args.maya else 'source + table' if args.strata else 'table')


if __name__ == '__main__':
    main()
