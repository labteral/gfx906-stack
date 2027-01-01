"""Audit a single serial Maya session using only task, engine and sensor counters."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tempfile

from maya_anchor135 import HERE, blob, require
from maya_power import integrate, matched
from maya_resume import DATA, measure, requests, sessions

MAIN = 'src/ds4/ds4_main.cpp'
DIGEST = '1c5ceddbb5a07491f4f15ca2dead32d789089f32e5b829e087d801ab962298d1'
PATCH = HERE / 'maya-rounds142.patch'
OUT = DATA / 'maya-rounds142.csv'
KEYS = (('131', 'A1', 'solo'), ('131', 'B1', 'solo'), ('131', 'B1', 'repeat'))
MARKER = 'maya ds4 serve: rounds142 '
PATTERN = re.compile(r'calls=(\d+) windows=(\d+) generated=(\d+) offered=(\d+) kept=(\d+) '
                     r'decode_ms=(\d+\.\d{3}) draft_calls=(\d+) draft_ms=(\d+\.\d{3}) verify_ms=(\d+\.\d{3})')


def parse(line):
    m = PATTERN.fullmatch(line.removeprefix(MARKER))
    require(line.startswith(MARKER) and m, 'invalid serial counter line')
    calls, windows, generated, offered, kept = map(int, m.groups()[:5])
    ms, drafts, draft_ms, verify_ms = float(m[6]), int(m[7]), float(m[8]), float(m[9])
    require(all(map(math.isfinite, (ms, draft_ms, verify_ms))) and ms > 0, 'bad interval')
    require(0 <= windows <= calls and windows <= offered <= windows * 15 and
            kept <= offered and generated > 0 and generated <= 1 + calls + kept, 'bad round accounting')
    return dict(calls=calls, windows=windows, generated=generated, offered=offered, kept=kept,
                decode_ms=ms, draft_calls=drafts, draft_ms=draft_ms, verify_ms=verify_ms)


def host(repo):
    original = blob(repo, MAIN)
    require(hashlib.sha256(original).hexdigest() == DIGEST, 'unpinned CLI')
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        path = tmp / MAIN
        path.parent.mkdir(parents=True)
        path.write_bytes(original)
        apply = ['git', 'apply', '--no-index', '--whitespace=error']
        sp.run([*apply, PATCH], cwd=tmp, check=True)
        s = path.read_text()
        require(s.count('counts142.record(off);') == 2 and 'drafts_offered > 0 ? 0 : 0' not in s
                and s.count('counts142.windows);') == 1, 'missing counter site')
        start = s.index('struct RoundCount142')
        code = s[start:s.index('\n};', start) + 3]
        program = '#include <cstdlib>\n#include <cstdio>\n' + code + r'''
int main() {
    RoundCount142 empty;
    empty.report(1, 0, 0, 0.125, 0, 0.0, 0.0);
    RoundCount142 c;
    int offers[] = {0, 3, 0, 1, 15, 0};
    for (int n : offers) c.record(n);
    c.report(17, 19, 10, 123.25, 4, 2.5, 65.75);
    if (c.calls != 6 || c.windows != 3 || empty.calls != 0) return 1;
}
'''
        # Also exercise the actual serial engine timestamp format with this counter.
        trace = s.index('std::fprintf(stderr, "maya ds4 serve: trace got=')
        statement = s[trace:s.index(');', trace)+2]
        program = program.replace('    c.report(17,', '''
    if (std::getenv("DS4_TURN_TRACE")) {
        double tr_got=41.0, tr_parsed=41.1, t0=42.2, t1=47.0, tr_first=47.1, t2=170.25;
        ''' + statement + '''
    }
    c.report(17,''')
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-x', 'c++', '-', '-o', 'probe'], cwd=tmp, input=program, text=True, check=True)
        for setting in (None, '', '0', '11', '1'):
            env = dict(os.environ)
            env.pop('DS4_TEST_ROUNDS142', None)
            env.pop('DS4_TURN_TRACE', None)
            if setting is not None:
                env['DS4_TEST_ROUNDS142'] = setting
            r = sp.run([tmp / 'probe'], cwd=tmp, env=env, capture_output=True, check=True, text=True)
            require(not r.stdout, 'unexpected protocol output')
            if setting == '1':
                first, second = map(parse, r.stderr.splitlines())
                require(first['calls'] == 0 and first['windows'] == 0 and second == dict(
                    calls=6, windows=3, generated=17, offered=19, kept=10, decode_ms=123.25,
                    draft_calls=4, draft_ms=2.5, verify_ms=65.75), 'counter mismatch')
            else:
                require(not r.stderr, 'counter enabled unexpectedly')
        from serial_clock330 import maya_spans
        env.update(DS4_TEST_ROUNDS142='1', DS4_TURN_TRACE='1')
        r = sp.run([tmp / 'probe'], cwd=tmp, env=env, capture_output=True, check=True, text=True)
        require(not r.stdout and len(r.stderr.splitlines()) == 3, 'unexpected trace output')
        trace_path = tmp / 'probe.log'
        trace_path.write_text(r.stderr.split('\n', 1)[1])
        span, = maya_spans(trace_path)
        require(span['got_us'] == 41000 and span['first_us'] == 47100 and
                abs(span['end_us'] - 170250) <= 50 and span['generated'] == 17 and
                span['rounds'] == 6, 'native engine trace mapping')
        sp.run([*apply, '-R', PATCH], cwd=tmp, check=True)
        require(path.read_bytes() == original, 'failed to restore CLI')
    print('PASS  serial counter, zero drafts, mixed plain steps, flag and reversal', file=sys.stderr)


def selected(directory, key, filename):
    with (directory / filename).open() as f:
        return [r for r in csv.DictReader(f) if tuple(r[k] for k in ('run', 'task', 'arm')) == key]


def link(spans, rows, direct=None):
    """Match both parts of continued requests. Never pool across a task or process."""
    expected = [(r['request'], part, r['generated'+suffix], r['decode_ms'+suffix])
                for r in rows for part, suffix in ((1, ''), (2, '2')) if r['generated'+suffix]]
    require(len(spans) == len(expected), 'missing or orphaned span')
    if direct is not None:
        require(len(direct) == len(expected), 'missing or extra direct counter')
    for i, (q, (request, part, n, ms)) in enumerate(zip(spans, expected)):
        require(tuple(int(q[k]) for k in ('request', 'span', 'generated')) == (request, part, n),
                'mismatched span')
        offered, kept, verified = map(int, (q['offered'], q['kept'], q['verified']))
        calls = verified - offered
        require(0 <= kept <= offered <= calls * 15 and 0 <= calls and n <= 1 + kept + calls,
                'inconsistent serial rounds')
        if direct is not None:
            v = direct[i]
            require((v['calls'], v['generated'], v['offered'], v['kept']) == (calls, n, offered, kept)
                    and abs(v['decode_ms'] - ms) <= .501, 'direct counters disagree with span')


def check_log(path, spans, rows):
    with path.open() as f:
        counters = [parse(line.rstrip('\n')) for line in f if line.startswith(MARKER)]
    link(spans, rows, counters)
    return sum(c['windows'] for c in counters)


def audit(directory, key, log=None):
    run, task, arm = key
    ledger = {(r['run'], r['task'], r['arm']): r for r in sessions(directory)}.get(key)
    require(ledger is not None, 'missing session')
    rows = requests(directory / 'maya-resume.csv')[key]
    spans = selected(directory, key, 'maya-decode.csv')
    turns = selected(directory, key, 'maya-turns.csv')
    require([int(r['turn']) for r in turns] == list(range(1, {'A1': 5, 'B1': 6}[task])) and
            [r['turn'] for r in rows] == [int(t['turn']) for t in turns for _ in range(int(t['steps']))],
            'missing, repeated or reordered turns')
    if ledger['status'] == 'pass':
        require(all(t['finish'] == 'stop' for t in turns) and ledger['tools'] > 0, 'unfinished live task')
    require(all(math.isfinite(v) for r in rows for v in r.values()), 'non-finite ledger value')
    link(spans, rows)
    if log is not None:
        windows = check_log(log, spans, rows)
        print(f'PASS  {len(spans)} direct span counts, {windows} verification windows', file=sys.stderr)
    _, samples, windows, power = matched(directory / f'maya-power-{run}-{task.lower()}-{arm}.csv')
    require(len(power) == len(rows) and float(windows[-1]['end_s']) <= ledger['wall'] + .01,
            'incomplete coverage or inconsistent elapsed time')
    for turn in [0] + [int(t['turn']) for t in turns]:
        group = [r for r in rows if not turn or r['turn'] == turn]
        ids = [r['request'] for r in group]
        timed = {r['request']: measure(r) for r in group if measure(r)[0] >= 32}
        require(timed, 'empty turn after cutoff')
        def total(field):
            return sum(int(q[field]) for q in spans if int(q['request']) in timed)
        tokens = sum(n for n, _ in timed.values())
        elapsed = sum(n / rate for n, rate in timed.values())
        calls = total('verified') - total('offered')
        a, b = float(windows[ids[0]-1]['start_s']), float(windows[ids[-1]-1]['end_s'])
        joules = integrate(samples, a, b)
        flows = [p for p in power if p[0] in timed]
        client_tokens = sum(p[5] for p in flows)
        client_s = sum(p[2] for p in flows)
        require(client_tokens == tokens - len(timed) and client_s > 0 and joules > 0, 'client interval')
        if not turn:
            require(tokens == ledger['tokens'] and math.isclose(tokens / elapsed, ledger['rate']),
                    'published session totals disagree')
        yield dict(run=run, task=task, arm=arm, quality=ledger['status'], turn=turn, requests=len(group),
                   timed=len(timed), spans=sum(int(q['request']) in timed for q in spans),
                   tokens=tokens, offered=total('offered'), kept=total('kept'), verified=total('verified'),
                   estimated_rounds=calls, tokens_per_round=tokens/calls, effective_ms_per_round=1000*elapsed/calls,
                   effective_ms_per_row=1000*elapsed/total('verified'), engine_tps=tokens/elapsed,
                   client_tps=client_tokens/client_s, requests_at20=sum(v >= 20 for n,v in timed.values()),
                   requests_at30=sum(v >= 30 for n,v in timed.values()), first_ttft_s=group[0]['ttft_ms']/1000,
                   median_ttft_s=median(r['ttft_ms'] for r in group)/1000, tools=sum(r['tools'] for r in group),
                   limits=sum(r['limit'] for r in group), interval_s=b-a, gpu_wh=joules/3600,
                   gpu_j_per_streamed_token=sum(p[4] for p in flows)/client_tokens,
                   task_s=ledger['wall'] if not turn else '')


def workload(directory, key):
    """Same counters do not establish equal input or output text."""
    request_fields = ('turn', 'prompt', 'reused', 'read', 'generated', 'prompt2', 'reused2', 'read2',
                      'generated2', 'output', 'tools', 'limit')
    span_fields = ('request', 'span', 'verified', 'kept', 'offered')
    return tuple(tuple(r[f] for f in fields) for name, fields in (
        ('maya-resume.csv', request_fields), ('maya-decode.csv', span_fields))
        for r in selected(directory, key, name))


def bracket(groups, directory=DATA):
    """Compare the candidate with both flanking controls, without pooling them."""
    require(len(groups) == 3, 'expected control, trial, control')
    whole = [g[0] for g in groups]
    require(len({(r['run'], r['task'], r['arm']) for r in whole}) == 3, 'reused session')
    require(len({r['task'] for r in whole}) == 1, 'mixed tasks')
    require(all(r['quality'] == 'pass' for r in whole), 'incomplete quality checks or failed session')
    before, trial, after = whole
    drift = 100 * (max(before['engine_tps'], after['engine_tps']) /
                   min(before['engine_tps'], after['engine_tps']) - 1)
    keys = [(r['run'], r['task'], r['arm']) for r in whole]
    memory_checked = 0
    if (directory / 'maya-memory.csv').is_file():
        for key in keys:
            entries = selected(directory, key, 'maya-memory.csv')
            require(len(entries) <= 1, 'duplicate memory audit')
            if entries:
                require(all(int(entries[0][field]) == 0 for field in
                            ('scratch_failures', 'gate_oom', 'down_oom', 'total_oom')), 'allocation failure')
                memory_checked += 1
    same_counts = len({workload(directory, k) for k in keys}) == 1
    for side, base in (('before', before), ('after', after)):
        def ratio(k):
            require(base[k] > 0, 'zero control denominator')
            return trial[k] / base[k]
        factor = ratio('tokens_per_round') / ratio('effective_ms_per_round')
        require(math.isclose(factor, ratio('engine_tps'), rel_tol=1e-10), 'round identity')
        yield dict(control=side, task=trial['task'], matching_counts=int(same_counts),
                   memory_checks=memory_checked, control_spread_pct=drift,
                   **{f'{k}_pct': 100 * (ratio(k) - 1) for k in (
                       'engine_tps', 'client_tps', 'tokens_per_round', 'effective_ms_per_round',
                       'effective_ms_per_row', 'first_ttft_s', 'median_ttft_s', 'task_s',
                       'gpu_wh', 'gpu_j_per_streamed_token')},
                   min_turn_tps=min(r['engine_tps'] for r in groups[1][1:]),
                   every_request_at30=int(trial['requests_at30'] == trial['timed']))


def serialize(rows):
    return [{k: f'{v:.6f}' if isinstance(v, float) else str(v) for k, v in r.items()} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--maya', type=Path, help='also compile and run the actual counter on a CPU')
    parser.add_argument('--log', type=Path, help='serial counter lines for exactly one session, excluding warmup')
    parser.add_argument('--csv', action='store_true', help='print fresh reference rows')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--session', nargs=3, metavar=('RUN', 'TASK', 'ARM'))
    mode.add_argument('--compare', nargs=3, metavar=('BEFORE', 'TRIAL', 'AFTER'),
                      help='three distinct RUN/TASK/ARM labels from the same controlled experiment')
    opt = parser.parse_args()
    require(not opt.log or opt.session, '--log requires one --session')
    if opt.maya:
        host(opt.maya)
    if opt.compare:
        keys = [tuple(k.split('/')) for k in opt.compare]
        require(all(len(k) == 3 for k in keys), 'use RUN/TASK/ARM')
        rows = serialize(bracket([list(audit(opt.data, k)) for k in keys], opt.data))
    elif opt.session:
        rows = serialize(audit(opt.data, tuple(opt.session), opt.log))
    else:
        rows = serialize(r for k in KEYS for r in audit(opt.data, k))
        if not opt.csv:
            with OUT.open() as f:
                require(list(csv.DictReader(f)) == rows, 'stale reference rows')
            print('PASS  three serial sessions, 14 turns, separate quality and sensor intervals')
            return
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
