#!/usr/bin/env python3
"""Compare original B1 verification positions with new simulated schedules.

Default checks the published counters. With --maya only, run a synthetic CPU
check. Historical mode additionally needs the tokenizer, the five-tool coding
schema as a JSON list, and one or more local RUN=DIR session directories.
The input files stay local. The two tables contain numeric counts per turn.
"""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_rewrite185 as replay
from maya_cache_replay import require
from maya_resume import DATA, requests, measure

base = replay.base
FIXED = DATA/'maya-session188.csv'
COLD = DATA/'maya-schedule188.csv'
RUNS = (105, 123, 131)
MODES = ('original', 'anchor', 'rewrite')
STEPS = (1, 3, 5)
MEASURED = tuple(range(1, 6))


def module(repo, work, name):
    path = work/Path(name).name
    path.write_bytes(base.blob(repo, name))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def renderer(repo, work, tokenizer, tools):
    tok = module(repo, work, 'tools/strata_tokenizer.py').Tokenizer.from_dir(tokenizer)
    require(tok.pre == 'deepseek3' and len(tok.tokens) == 129280, 'wrong tokenizer')
    encoder = module(repo, work, 'serve/ds41_encoding.py')
    require(isinstance(tools, list) and all(t['type'] == 'function' for t in tools), 'tool schema')

    def render(msgs):
        history = copy.deepcopy(msgs)
        require(history[0]['role'] == 'system', 'missing system message')
        history[0]['tools'] = tools
        p = encoder.encode_messages(history, thinking_mode='thinking', drop_thinking=False, reasoning_effort='high')
        # Mirror Maya's plain_spans_for_prompt, including literal text in tool output.
        ordinary, cursor = [], 0
        for start, end in p.special_spans:
            if start > cursor:
                ordinary.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < len(p):
            ordinary.append((cursor, len(p)))
        return tok.encode(str(p), parse_special=True, plain=ordinary)
    return render


def ledger(run):
    key = str(run), 'B1', 'solo'
    req = requests()[key]
    spans = [r for r in base.read(DATA/'maya-decode.csv') if (r['run'], r['task'], r['arm']) == key]
    for tag, span in enumerate(spans, 2):
        j = int(span['request'])-1
        row = req[j]
        suffix = '' if span['span'] == '1' else '2'
        n = row['generated'+suffix]
        require(n == int(span['generated']) and n > 1, 'span length')
        turn = row['turn'] if measure(row)[0] >= 32 else 0
        yield tag, j, turn, row, row['prompt'+suffix], n, int(span['kept']), int(span['offered'])


def cases(run, directory, render):
    session = json.loads((directory/'session.json').read_text())
    require(session['task'] == 'B' and session['done'] and not session['partial']
            and session['judge']['rename_exact'] and session['after_rename'].endswith('\n'), 'wrong session')
    records = defaultdict(list)
    with (directory/'rounds.tsv').open() as f:
        data = csv.reader(f, delimiter='\t')
        require(next(data)[:3] == ['# tag', 'position', 'source'], 'round schema')
        for label, pos, src, made, offered, kept, _ in data:
            if label == 'r1':
                continue  # initial warm-up is outside the task
            require(label.startswith('r') and src in ('lookup','dspark'), 'round tag')
            k, v, a = map(int, (made, offered, kept))
            require(0 <= a <= v <= k <= 15 and (src != 'lookup' or v > 0), 'draft length')
            records[int(label[1:])].append((int(pos), src, v, a))
    entries = list(ledger(run))
    require(len(session['req']) == 1+max(x[1] for x in entries) and
            set(records) == {x[0] for x in entries}, 'missing request')
    current = None
    for tag, j, turn, row, start, n, kept, offered in entries:
        if current != j:
            r = session['req'][j]
            require((r['prompt'], r['out'], r['user_turn']+1) ==
                    (row['prompt'], row['output'], row['turn']), 'request drift')
            x = render(r['messages'])
            tokens = render(r['messages']+[r['reply']])
            require(len(x) == r['prompt'] and tokens[:len(x)] == x and
                    len(tokens)-len(x) == r['out'], 'cannot reconstruct prompt and response lengths')
            current = j
        events = {}
        next_pos = start
        for pos, src, v, a in records[tag]:
            require(next_pos <= pos and pos+a < start+n, 'overlapping accepted positions')
            events[pos-start] = (src, v, a)
            next_pos = pos+a+1
        require(sum(x[1] for x in events.values()) == offered and
                sum(x[2] for x in events.values()) == kept, 'span counts')
        yield turn, tokens[:start], tokens[start:start+n], events


def call(work, items):
    raw, direct = [], []
    for _, x, y, events in items:
        prefix = ' '.join(map(str, x))
        body = ' '.join(f'{v} {int(j in events)}' for j, v in enumerate(y))
        raw.append(f"{len(x)} {len(y)} " + prefix + ' ' + body)
        direct.append(f"{len(x)} {len(x)} {len(y)} " + prefix + ' ' + ' '.join(map(str, y)))
    env = dict(os.environ, DS4_TEST_ANCHOR135='1', DS4_TEST_REWRITE186='1')

    def execute(program, data):
        out = sp.check_output(program, input='\n'.join(data)+'\n', cwd=work, text=True, env=env)
        return iter([list(map(int, row.split())) for row in out.splitlines()])
    return execute(['./positions'], raw), execute(['./replay', '--prefilled'], direct)


def compare(work, run, items):
    fixed, cold = call(work, items)
    positions, schedules = defaultdict(Counter), defaultdict(Counter)
    for turn, _, y, events in items:
        p = positions[turn]
        p.update(spans=1, output=len(y), logged=len(events))
        for j, (src, v, a) in events.items():
            n, b, na, h, ne, e, at, rec = next(fixed)
            require(0 <= b <= n <= 15 and 0 <= h <= na == ne <= 15 and 0 <= e <= ne, 'window')
            require(-1 <= at < ne and (at >= 0 or e == h) and rec in (0, 1), 'change')
            p.update(changed=int(at >= 0))
            if src == 'lookup':
                require(n >= v and min(b, v) == a, 'reconstructed prefix differs from logged acceptance')
                p.update(lookup=1, lookup_offered=v, lookup_kept=a, original=min(v,b),
                         anchor=min(v,h), rewrite=min(v,e), tail=int(a == len(y)-j-1 < v),
                         longer=int(min(v,e) > a), shorter=int(min(v,e) < a),
                         lookup_changed=int(0 <= at < v))
            else:
                p.update(dspark=1, dspark_offered=v, dspark_kept=a)
                if rec:
                    # These hypothetical extensions can overlap other rounds.
                    p.update(recovered=1, full=int(h == 15), more=int(h > a), less=int(h < a))
        for step in STEPS:
            for mode in MODES:
                r = dict(zip(replay.METRICS, next(cold), strict=True))
                require(r['tokens'] == len(y)-1, 'first token belongs to prefill')
                schedules[turn,step,mode].update(r)
    require(next(fixed, None) is None and next(cold, None) is None, 'unexpected counters')
    fields = ('spans', 'output', 'logged', 'lookup', 'lookup_offered', 'lookup_kept', 'original',
              'anchor', 'rewrite', 'tail', 'longer', 'shorter', 'changed', 'lookup_changed', 'dspark',
              'dspark_offered', 'dspark_kept', 'recovered', 'more', 'less', 'full')
    fixed_rows = [dict(run=run, turn=t, **{k:p[k] for k in fields}) for t,p in sorted(positions.items())]
    cold_rows = [dict(run=run, turn=t, fallback=s, mode=m, **v) for (t,s,m),v in sorted(schedules.items())]
    return fixed_rows, cold_rows


def check(fixed, cold, runs):
    table = {(r['run'], r['turn']): r for r in fixed}
    expected = {(run, t) for run in runs for t in (0, *MEASURED)}
    require(set(table) == expected and len(table) == len(fixed), 'wrong fixed grid')
    control = {}
    for run in runs:
        for _, _, t, _, _, n, kept, offered in ledger(run):
            group = control.setdefault((run, t), Counter())
            group.update(spans=1, output=n, kept=kept, offered=offered)
    for key, r in table.items():
        ref = control[key]
        require(min(r.values()) >= 0 and all(r[k] == ref[k] for k in ('spans', 'output')), 'ledger')
        require(r['lookup']+r['dspark'] == r['logged'] <= r['output'] and
                r['logged'] + ref['kept'] <= r['output'], 'position coverage')
        for k in ('kept', 'offered'):
            require(r['lookup_'+k]+r['dspark_'+k] == ref[k], 'span totals')
        require(r['lookup_kept'] == r['original'] and
                max(r['original'], r['anchor'], r['rewrite']) <= r['lookup_offered'] <= 15*r['lookup'],
                'reference or matched totals')
        require(r['dspark_kept'] <= r['dspark_offered'] <= 5*r['dspark'], 'alternative')
        require(r['longer']+r['shorter'] <= r['lookup'] and r['tail'] <= r['lookup'] and
                r['lookup_changed'] <= min(r['changed'], r['lookup']) and
                abs(r['rewrite']-r['anchor']) <= 15*r['lookup_changed'], 'changes')
        require(r['more']+r['less'] <= r['recovered'] <= r['dspark'] and r['full'] <= r['more'],
                'recoveries')
    ticks = {(r['run'], r['turn'], r['fallback'], r['mode']): r for r in cold}
    require(set(ticks) == {(*k, s, m) for k in expected for s in STEPS for m in MODES}
            and len(ticks) == len(cold), 'wrong simulated grid')
    for (run,t,s,m), r in ticks.items():
        n, calls, lk, v, k, recovered, units, rows, changed, used, hit, miss = [r[f] for f in replay.METRICS]
        require(min(r[f] for f in replay.METRICS) >= 0 and
                n == control[run,t]['output']-control[run,t]['spans'], 'simulation coverage')
        require(lk <= calls <= n and lk <= v <= 15*lk and k <= v and
                calls+k <= n <= lk+k+s*(calls-lk) and rows == n+v-k, 'simulation counts')
        require(6*(rows-calls) <= units-20*calls <= 8*(rows-calls), 'work prior')
        require(hit+miss <= used <= min(changed,lk) and changed <= calls and hit <= k
                and miss <= v-k and recovered <= calls, 'proposal counts')
        require((m == 'rewrite' or not changed) and (m != 'original' or not recovered), 'mode')
        if m == 'rewrite' and not changed:
            require(all(r[f] == ticks[run,t,s,'anchor'][f] for f in replay.METRICS), 'unexpected drift')


def synthetic(work):
    x = list(range(20, 84)) + [1, 0]
    y = x[:54]
    # The first draft starts after a three-token match. Truncate the next
    # at a deliberate mismatch, leaving room for a third lookup.
    y[23] = 900
    events = {2: ('lookup', 15, 15), 18: ('lookup', 10, 4), 31: ('lookup', 15, 15)}
    fixed, cold = compare(work, 1, [(1, x, y, events)])
    require(fixed[0]['original'] == 34 and all(r['tokens'] == 53 for r in cold), 'synthetic baseline')
    events[18] = ('lookup', 10, 5)
    try:
        compare(work, 1, [(1, x, y, events)])
    except ValueError as exc:
        require('prefix differs' in str(exc), 'wrong error')
        return
    raise ValueError('accepted incorrect attribution')


def published(path, runs):
    return [{k: v if k == 'mode' else int(v) for k,v in r.items()}
            for r in base.read(path) if int(r['run']) in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--tools', type=Path, help='local B1 tool schema in JSON')
    parser.add_argument('--archive', action='append', metavar='RUN=DIR')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--csv', choices=('positions', 'schedule'))
    opts = parser.parse_args()
    require(bool(opts.archive) == bool(opts.tools) == bool(opts.tokenizer), 'incomplete replay input')
    require(opts.maya or not (opts.archive or opts.sanitize), 'missing Maya checkout')
    require(not opts.csv or opts.archive, 'missing local input')
    if not opts.maya:
        check(published(FIXED, RUNS), published(COLD, RUNS), RUNS)
        print('PASS  B1 position controls and simulated schedules')
        return
    os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        os.environ.update(TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+'/modules')
        replay.build(opts.maya, work, opts.sanitize, pilot=True, session=True)
        synthetic(work)
        if not opts.archive:
            print('PASS  prefilling, competing lookups and rejection of mismatched counts')
            return
        render = renderer(opts.maya, work, opts.tokenizer, json.loads(opts.tools.read_text()))
        runs = {int(arg.split('=', 1)[0]): Path(arg.split('=', 1)[1]) for arg in opts.archive}
        require(len(runs) == len(opts.archive) and set(runs) <= set(RUNS), 'unexpected session')
        fixed, cold = [], []
        for run in sorted(runs):
            a, b = compare(work, run, list(cases(run, runs[run], render)))
            fixed.extend(a)
            cold.extend(b)
        check(fixed, cold, runs)
        if opts.csv:
            base.emit(fixed if opts.csv == 'positions' else cold)
        else:
            require(fixed == published(FIXED, runs) and cold == published(COLD, runs), 'different replay')
            print('PASS  B1 position and cold schedule replay')


if __name__ == '__main__':
    main()
