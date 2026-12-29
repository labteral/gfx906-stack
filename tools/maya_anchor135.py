"""Audit lookup limits and compare the actual original / patched suffix drafter on CPU."""
import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess as sp
import sys
import tempfile
from collections import Counter
from pathlib import Path

from maya_draft_trim import DATA, TASKS, require, totals

PIN = '51748ca0ee993e970e7dd15f06bbac624531e102'
HERE = Path(__file__).resolve().parent
PATCH = HERE / 'maya-anchor135.patch'
HIST = DATA / 'maya-lookup135.csv'
OUT = DATA / 'maya-anchor135.csv'
METRICS = ('tokens', 'rounds', 'lookups', 'offered', 'kept', 'recovered')
MODES = ('control', 'anchor')
SIZES = [(step, cap) for step in (1, 3, 5) for cap in (7, 15)]


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def emit(data):
    w = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    w.writeheader()
    w.writerows(data)


def extract(root):
    for task in TASKS:
        spans, selected, *_ = totals(task)
        hist, counts = Counter(), Counter()
        with (root / f'live131-{task[0]}-solo' / 'rounds.tsv').open() as f:
            rows = csv.reader(f, delimiter='\t')
            next(rows)
            for tag, _, source, made, offered, kept, _ in rows:
                if tag == 'r1':
                    continue
                i = int(tag[1:])-2
                v, k = int(offered), int(kept)
                require(0 <= i < len(spans) and 0 <= k <= v <= int(made) < 16, 'bad round')
                require(source in ('lookup', 'dspark'), 'draft source')
                counts[i, 'offered'] += v
                counts[i, 'kept'] += k
                if source == 'lookup' and int(spans[i]['request']) in selected:
                    hist[v, k] += 1
        for i, span in enumerate(spans):
            for col in ('kept', 'offered'):
                require(counts[i, col] == int(span[col]), 'span mismatch')
        for (offered, kept), count in sorted(hist.items()):
            yield dict(task=task, offered=offered, kept=kept, rounds=count)


def check_hist(data):
    refs = read(DATA / 'maya-draft-trim.csv')
    widths = read(DATA / 'maya-xq134.csv')
    require({r['task'] for r in data} == set(TASKS), 'lookup tasks')
    for task in TASKS:
        hist = [(int(r['offered']), int(r['kept']), int(r['rounds']))
                for r in data if r['task'] == task]
        require(len(set((v, k) for v, k, _ in hist)) == len(hist), 'duplicate lookup cell')
        require(all(0 <= k <= v < 16 and n > 0 for v, k, n in hist), 'lookup counts')
        ref, = (r for r in refs if r['task'] == task and r['source'] == 'lookup')
        for name, value in zip(('offered', 'kept', 'rejections'),
                               (sum(n*v for v,k,n in hist), sum(n*k for v,k,n in hist),
                                sum(n for v,k,n in hist if k < v))):
            require(value == int(ref[name]), 'lookup totals')
        for r in widths:
            if r['task'] == task:
                w = int(r['width'])
                count = sum(n for v,k,n in hist if v+1 == w)
                # The 131 DSpark drafter made at most five proposals.
                require(count <= int(r['rounds']) and (w <= 6 or count == int(r['rounds'])), 'width')
        for cap in (7, 11, 14):
            lost = sum(n*max(0, k-cap) for v,k,n in hist)
            avoided = sum(n*(v-max(cap, k)) for v,k,n in hist if v > cap)
            print(task, 'cap', cap, 'accepted cut', lost, 'unaccepted cut', avoided, file=sys.stderr)


def blob(repo, path):
    return sp.check_output(['git', '-C', repo, 'show', PIN+':'+path])


def corpus(repo, work, tokenizer, session):
    # Re-tokenize files in isolation. Never execute benchmark text or save token IDs.
    module = work / 'strata_tokenizer.py'
    module.write_bytes(blob(repo, 'tools/strata_tokenizer.py'))
    spec = importlib.util.spec_from_file_location('strata_tokenizer', module)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc = mod.Tokenizer.from_dir(tokenizer)
    require(enc.pre == 'deepseek3' and len(enc.tokens) == 129280, 'wrong tokenizer')

    def encode(text):
        ids = enc.encode(text)
        require(enc.decode(ids) == text, 'token round trip')
        return ids

    if session:
        obj = json.loads(session.read_text())
        a, b = obj['before_rename'], obj['after_rename']
        require(obj['done'] and not obj['partial'] and obj['judge']['rename_exact']
                and a != b and b.endswith('\n'), 'expected the exact B1 edit')
        yield 'B1-file', encode(a)+[1, 0], encode(b)
    rows = sp.check_output(['git', '-C', repo, 'ls-tree', '-l', PIN+':tools'], text=True)
    for row in rows.splitlines():
        info, name = row.split('\t', 1)
        if not name.endswith('.py') or not 4096 <= int(info.split()[-1]) <= 16384:
            continue
        a = blob(repo, 'tools/'+name).decode()
        words = Counter(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]{5,}\b', a))
        word, _ = words.most_common(1)[0]
        b = re.sub(r'\b'+word+r'\b', word+'_edited', a)
        original = encode(a)
        yield 'substitution', original+[1, 0], encode(b)
        half = len(original)//2
        yield 'continuation', original[:half], original[half:]


def build(repo, tokenizer=None, session=None, sanitize=False, ramp=False):
    cxx = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Iinclude', '-I.']
    sizes = SIZES
    if ramp:
        cxx.append('-DCHECK_RAMP180')
        sizes = [(s,c,p) for s in (1,3,5) for p in ('match','policy') for c in (7,15,11,0)]
    if sanitize:
        cxx += ['-g', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        spec = 'src/spec/'
        paths = ('include/maya/spec/suffix_drafter.hpp', 'include/maya/spec/draft_policy.hpp',
                 spec+'suffix_drafter.cpp', spec+'suffix_drafter_test.cpp', spec+'draft_policy.cpp',
                 'src/ds4/ds4_main.cpp')
        files = {path:blob(repo, path) for path in paths}
        for path, data in files.items():
            (work/path).parent.mkdir(parents=True, exist_ok=True)
            (work/path).write_bytes(data)

        def run(*cmd, **kw):
            return sp.run(cmd, check=True, cwd=work, **kw)

        def compile_lookup(original):
            main = (work/paths[-1]).read_text()
            start = main.index('struct Lookup {')
            (work/'lookup.inc').write_text(main[start:main.index('\n};', start)+3])
            if not original:
                require(main.count('lk->propose(std::min(room, m.verify_max()) - 1)') == 2,
                        'both proposal paths')
            flags = ['-DORIGINAL'] if original else []
            run(*cxx, *flags, HERE/'maya_anchor135.cpp', paths[2], paths[4],
                '-o', 'original' if original else 'patched')

        compile_lookup(True)
        run('git', 'apply', '--no-index', '--whitespace=error', PATCH)
        compile_lookup(False)
        run(*cxx, paths[2], paths[3], '-o', 'unit')
        run('./unit', stdout=sys.stderr)
        run('git', 'apply', '--no-index', '-R', PATCH)
        require(all((work/f).read_bytes() == data for f,data in files.items()), 'reversal')
        env = os.environ.copy()
        env.pop('DS4_TEST_ANCHOR135', None)
        for flag in (None, '', '0', '11', '-1', '1'):
            opts = env if flag is None else dict(env, DS4_TEST_ANCHOR135=flag)
            run('./patched', str(int(flag == '1')), env=opts)
        if not tokenizer:
            return []
        cases = list(corpus(repo, work, tokenizer, session))
        raw = ''.join(' '.join(map(str, (len(a), len(b), *a, *b)))+'\n' for _, a, b in cases)

        def simulate(exe, flag):
            result = run(exe, input=raw, env=dict(env, DS4_TEST_ANCHOR135=flag),
                         stdout=sp.PIPE, text=True)
            rows = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
            require(len(rows) == len(cases)*len(sizes), 'missing replay')
            return rows

        ref = simulate('./original', '0')
        require(simulate('./patched', '0') == ref, 'off switch differs')
        alt = simulate('./patched', '1')
        if ramp:
            return [(cases[i//len(sizes)][0],*sizes[i%len(sizes)],m,*row)
                    for m,results in zip(MODES,(ref,alt)) for i,row in enumerate(results)]
        groups = {}
        for i, (control, candidate) in enumerate(zip(ref, alt)):
            group, _, target = cases[i//len(SIZES)]
            step, cap = SIZES[i%len(SIZES)]
            for mode, row in zip(MODES, (control, candidate)):
                require(len(row) == len(METRICS) and row[0] == len(target), 'output size')
                key = group, step, cap, mode
                agg = groups.setdefault(key, Counter())
                agg.update(dict(zip(METRICS, row)))
                agg['files'] += 1
                agg['fewer'] += row[1] < control[1]
                agg['more'] += row[1] > control[1]
        return [dict(group=g, fallback=s, cap=c, mode=m, **v) for (g,s,c,m),v in groups.items()]


def check(data, private=True):
    groups = {'substitution':95, 'continuation':95}
    if private:
        groups['B1-file'] = 1
    expect = {(g, s, c, m) for g in groups for s,c in SIZES for m in MODES}
    sizes = {}
    for r in data:
        g, m = r['group'], r['mode']
        s, c = int(r['fallback']), int(r['cap'])
        expect.remove((g,s,c,m))
        n, rounds, lookups, v, k, hits = (int(r[f]) for f in METRICS)
        f, fewer, more = (int(r[q]) for q in ('files','fewer','more'))
        require(f == groups[g] and n == sizes.setdefault(g,n) and 0 <= fewer <= f-more <= f, 'files')
        require(0 <= k <= v <= c*lookups and 0 <= hits <= rounds and s*lookups <= v, 'proposals')
        require(0 <= lookups <= rounds and rounds+k <= n <= lookups+k+s*(rounds-lookups), 'steps')
        require(m == 'anchor' or hits == fewer == more == 0, 'control')
    require(not expect, 'incomplete replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--maya', type=Path, help='local Git repository with the pinned Maya commit')
    source.add_argument('--rounds', type=Path, help='private directory of 131 solo runs')
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--session', type=Path, help='verified 131 B1 solo session')
    parser.add_argument('--sanitize', action='store_true')
    a = parser.parse_args()
    if (a.session and not a.tokenizer) or ((a.sanitize or a.tokenizer) and not a.maya):
        parser.error('use --maya with --tokenizer or --sanitize, and --tokenizer with --session')
    if a.rounds:
        data = list(extract(a.rounds))
        check_hist(data)
        emit(data)
    elif a.maya:
        data = build(a.maya, a.tokenizer, a.session, a.sanitize)
        if data:
            check(data, bool(a.session))
            emit(data)
    else:
        check_hist(read(HIST))
        check(read(OUT))


if __name__ == '__main__':
    main()
