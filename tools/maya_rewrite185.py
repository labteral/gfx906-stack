#!/usr/bin/env python3
"""Replay edits with Maya's policy and a limit of 16 positions. Check the table by default.

Threshold 0 disables rewriting. 'changed' counts modified drafts, 'used' those
whose first differing position reached the selected window. 'hit' and 'miss'
judge that position only if verification reached it. File directions compare
against threshold 0 within each group, fallback and index. Units20 is the
fixed prior from 180, without the CPU cost of learning or drafting.

The 'partial' control changes the first half of occurrences. 'rename'
replaces the full identifier. Only the fixture builder knows the edit.
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_anchor135 as base
import maya_ramp180 as prior
from maya_cache_replay import require

REPORT = base.DATA / 'maya-rewrite185.csv'
GROUPS = ('substitution', 'continuation', 'copy', 'first', 'twice', 'thrice', 'partial', 'rename')
GRID = [(s, m) for s in (1, 3, 5) for m in base.MODES]
THRESHOLDS = (0, 2, 3)
METRICS = (*base.METRICS, 'units20', 'rows', 'changed', 'used', 'hit', 'miss')
# Public policy rows, fallback 3 and limit 16, from docs/maya-ramp180.md.
REF = {'substitution': ((31107, 272210), (26896, 272479)),
       'continuation': ((41687, 129697), (41677, 129701))}


def corpus(repo, work, tokenizer, session=None, frame=None):
    path = work / 'strata_tokenizer.py'
    path.write_bytes(base.blob(repo, 'tools/strata_tokenizer.py'))
    spec = importlib.util.spec_from_file_location('strata_tokenizer', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc = mod.Tokenizer.from_dir(tokenizer)
    require(enc.pre == 'deepseek3' and len(enc.tokens) == 129280, 'wrong tokenizer')

    def encode(text):
        ids = enc.encode(text)
        require(enc.decode(ids) == text, 'token round trip')
        return ids

    if session:
        import json
        obj = json.loads(session.read_text())
        a, b = obj['before_rename'], obj['after_rename']
        require(obj['done'] and not obj['partial'] and obj['judge']['rename_exact']
                and a != b and b.endswith('\n'), 'expected the exact B1 edit')
        src = encode(a)
        yield 'B1-file', src+[1, 0], len(src), encode(b)
        if frame:
            yield from frame(encode, a, b, None)
    tree = sp.check_output(['git', '-C', repo, 'ls-tree', '-l', base.PIN+':tools'], text=True)
    for row in tree.splitlines():
        info, name = row.split('\t', 1)
        if not name.endswith('.py') or not 4096 <= int(info.split()[-1]) <= 16384:
            continue
        text = base.blob(repo, 'tools/'+name).decode()
        words = Counter(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]{5,}\b', text))
        word, freq = words.most_common(1)[0]
        alternate = 'v'+word[::-1]
        require(freq > 3 and alternate not in words, 'invalid rename or stopping control')
        pattern = re.compile(r'\b'+word+r'\b')
        src = encode(text)
        half = len(src)//2
        prompt = src+[1, 0]
        yield 'substitution', prompt, len(src), encode(pattern.sub(word+'_edited', text))
        yield 'continuation', src[:half], half, src[half:]
        yield 'copy', prompt, len(src), src
        for label, count in (('first', 1), ('twice', 2), ('thrice', 3), ('partial', freq//2)):
            yield label, prompt, len(src), encode(pattern.sub(word+'_edited', text, count=count))
        yield 'rename', prompt, len(src), encode(pattern.sub(alternate, text))
        if frame:
            yield from frame(encode, text, pattern.sub(word+'_edited', text),
                             pattern.sub(word+'_edited', text, count=2))


def build(repo, work, sanitize, pilot=False, session=False):
    paths = ('include/maya/spec/suffix_drafter.hpp', 'include/maya/spec/draft_policy.hpp',
             'src/spec/suffix_drafter.cpp', 'src/spec/draft_policy.cpp', 'src/ds4/ds4_main.cpp')
    for path in paths:
        (work/path).parent.mkdir(parents=True, exist_ok=True)
        (work/path).write_bytes(base.blob(repo, path))
    sp.run(['git', 'apply', '--no-index', '--whitespace=error', base.PATCH], cwd=work, check=True)
    if pilot:
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', base.HERE/'maya-rewrite186.patch'],
               cwd=work, check=True)
    main = (work/paths[-1]).read_text()
    start = main.index('struct Lookup {')
    (work/'lookup.inc').write_text(main[start:main.index('\n};', start)+3])
    flags = ['-g', '-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if sanitize else []
    if pilot:
        flags.extend(['-DDS4_TEST_REWRITE186=1', '-I'+str(base.HERE)])
    cxx = os.environ.get('CXX', 'c++')
    units = [('maya_rewrite185.cpp', 'replay')]
    if session:
        require(pilot, 'session replay needs the automatic lookup')
        units.append(('maya_session188.cpp', 'positions'))
    for source, target in units:
        sp.run([cxx, '-std=c++17', '-O2', '-Iinclude', '-I.', *flags,
                base.HERE/source, *paths[2:4], '-o', target], cwd=work, check=True)


def aggregate(cases, output, pilot_groups=None):
    groups = pilot_groups or (GROUPS + (('B1-file',) if any(c[0] == 'B1-file' for c in cases) else ()))
    grid = [pair for pair in GRID if not pilot_groups or pair[1] == 'anchor']
    thresholds = (0, 2) if pilot_groups else THRESHOLDS
    cells = defaultdict(Counter)
    lines = iter(output.splitlines())
    for group, _, _, target in cases:
        require(group in groups, 'unknown workload')
        for step, mode in grid:
            for threshold in thresholds:
                r = dict(zip(METRICS, map(int, next(lines).split()), strict=True))
                t, rounds, lookups, offered, kept, recovered, units, rows, changed, used, hit, miss = r.values()
                require(min(r.values()) >= 0 and hit <= kept and miss <= offered-kept, 'invalid counts')
                require(t == len(target) and lookups <= rounds <= t, 'target coverage')
                require(0 <= kept <= offered <= lookups*15 and lookups <= offered, 'draft counts')
                require(rounds+kept <= t <= lookups+kept+step*(rounds-lookups), 'commits')
                require(0 <= hit+miss <= used <= min(lookups, changed) and changed <= rounds, 'rewrites')
                if not threshold or group in ('copy', 'first') or (group == 'twice' and threshold == 3):
                    require(not changed, 'rewrite without sufficient evidence')
                require(0 <= recovered <= rounds and (mode == 'anchor' or not recovered), 'anchor')
                require(rows == t+offered-kept and 6*(rows-rounds) <= units-20*rounds <= 8*(rows-rounds),
                        'verification width or cost')
                if not threshold:
                    ref = r
                if not changed:
                    require(r == ref, 'policy drift without proposals')
                cell = cells[group, step, mode, threshold]
                cell.update(r)
                cell['files'] += 1
                for field in ('rounds', 'rows', 'units20'):
                    cell[field+'_lower'] += r[field] < ref[field]
                    cell[field+'_higher'] += r[field] > ref[field]
    require(next(lines, None) is None and len(cells) == len(groups)*len(grid)*len(thresholds), 'case grid')
    for group, values in REF.items():
        for mode, pair in zip(base.MODES, values, strict=True):
            if pilot_groups and mode != 'anchor':
                continue
            r = cells[group, 3, mode, 0]
            require((r['rounds'], r['rows']) == pair, '180 policy drift')
    rows = []
    for (g, s, m, c), v in cells.items():
        require(v['files'] == (1 if g.startswith('B1-') else 95), 'file count')
        rows.append(dict(group=g, fallback=s, mode=m, threshold=c, **v))
    return rows


def check(rows, private=True, pilot_groups=None):
    refs = {(r['group'], r['fallback'], r['mode']): r for r in prior.read()
            if r['limit'] == '16' and r['selector'] == 'policy'}
    groups = pilot_groups or (GROUPS + (('B1-file',) if private else ()))
    columns = (*METRICS, 'files', 'rounds_lower', 'rounds_higher', 'rows_lower', 'rows_higher',
               'units20_lower', 'units20_higher')
    expected = {(g, s, m, c) for g in groups for s, m in GRID for c in THRESHOLDS
                if not pilot_groups or (m == 'anchor' and c in (0, 2))}
    cells = {}
    for r in rows:
        key = g, s, m, c = (r['group'], r['fallback'], r['mode'], r['threshold'])
        require(key in expected and key not in cells, 'invalid or duplicate cell')
        require(all(type(r[k]) is int and r[k] >= 0 for k in columns), 'invalid count')
        require(r['files'] == (1 if g.startswith('B1-') else 95), 'case count')
        t, n, lk, offered, kept, rec, units, work, changed, used, hit, miss = [r[k] for k in METRICS]
        require(lk <= n <= t and lk <= offered <= 15*lk and kept <= offered, 'window coverage')
        require(n + kept <= t <= lk + kept + s*(n-lk) and work == t + offered - kept, 'target coverage')
        require(6*(work-n) <= units-20*n <= 8*(work-n), 'invalid cost')
        require(rec <= n and (m == 'anchor' or rec == 0) and
                hit+miss <= used <= min(changed,lk) and changed <= n and hit <= kept and
                miss <= offered-kept, 'invalid change counts')
        if not c or g in ('copy', 'first', 'continuation') or (g == 'twice' and c == 3):
            require(not changed, 'unexpected rewrite')
        if not c and (g, s, m) in refs:
            require(all(r[k] == refs[g, s, m][k] for k in (*prior.METRICS, 'rows')), 'control changed')
        cells[key] = r
    require(set(cells) == expected, 'missing replay cases')
    for (g, s, m, c), r in cells.items():
        ref = cells[g, s, m, 0]
        require(r['tokens'] == ref['tokens'], 'target drift')
        if not r['changed']:
            require(all(r[k] == ref[k] for k in METRICS), 'drift without rewrites')
        for field in ('rounds', 'rows', 'units20'):
            low, high = r[field+'_lower'], r[field+'_higher']
            require(low+high <= min(r['files'], r['changed']), 'too many changed files')
            diff = r[field] - ref[field]
            require((low or diff >= 0) and (high or diff <= 0) and
                    (not low or high or diff < 0) and (not high or low or diff > 0), 'file direction')
    return cells


def published(private=True):
    return [{k: v if k in ('group', 'mode') else int(v) for k,v in row.items()}
            for row in base.read(REPORT) if private or row['group'] != 'B1-file']


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--session', type=Path, help='optional local B1 exact-rename result')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--csv', action='store_true')
    args = parser.parse_args()
    if not args.maya:
        require(not (args.tokenizer or args.session or args.sanitize or args.csv), 'missing --maya')
        check(published())
        print('PASS  Maya rewrite counts and policy controls')
        return
    require(args.tokenizer, 'missing --tokenizer')
    os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        os.environ.update(TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+'/modules')
        build(args.maya, work, args.sanitize)
        cases = list(corpus(args.maya, work, args.tokenizer, args.session))
        raw = ''.join(' '.join(map(str, (len(a), s, len(b), *a, *b)))+'\n' for _, a, s, b in cases)
        output = sp.check_output(['./replay'], cwd=work, input=raw, text=True)
        rows = aggregate(cases, output)
        check(rows, bool(args.session))
        if args.csv:
            base.emit(rows)
        else:
            require(rows == published(bool(args.session)), 'different replay')
            print('PASS  Maya rewrite replay')


if __name__ == '__main__':
    main()
