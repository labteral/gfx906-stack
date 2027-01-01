#!/usr/bin/env python3
"""Audit whole-task GPU energy and compare serial, unforced Radeon VII sessions."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

from maya_power import integrate, intervals
from maya_rounds142 import DATA, KEYS, audit, require, serialize
from serial_clock330 import ERROR_S, engine_metrics, engine_times


TABLE = DATA / 'maya-task327.csv'
WORK = ('turn', 'input_id', 'output_id', 'prompt', 'cached', 'out', 'finish', 'draft', 'acc', 'rounds')


def positive(value, field):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, field)
    return value


def task(path, task_s):
    """Keep short calls in latency and energy. Only decode has a length cutoff."""
    positive(task_s, 'invalid task duration')
    sensor, windows, power = intervals(path)
    require(len(windows) == len(power) and float(windows[-1]['end_s']) <= task_s, 'incomplete session')
    joules = positive(integrate(sensor, 0, task_s), 'invalid task energy')
    first = math.fsum(p[3] for p in power)
    after = math.fsum(p[4] for p in power)
    gaps = math.fsum(integrate(sensor, left, right) for left, right in zip(
        [0] + [float(w['end_s']) for w in windows],
        [float(w['start_s']) for w in windows] + [task_s]) if right > left)
    require(math.isclose(first + after + gaps, joules, rel_tol=1e-9), 'unaccounted task energy')
    timed = [p for p in power if p[5]+1 >= 32]
    require(timed, 'no timed requests')
    rates = [p[5]/p[2] for p in timed]
    summary = dict(requests=len(power), timed=len(timed), first_payload_s=power[0][1],
                   median_payload_s=median(p[1] for p in power),
                   median_client_tps=median(rates),
                   client_tps=sum(p[5] for p in timed)/math.fsum(p[2] for p in timed),
                   at20=sum(v >= 20 for v in rates), at30=sum(v >= 30 for v in rates),
                   task_s=task_s, to_payload_wh=first/3600, after_payload_wh=after/3600,
                   other_wh=gaps/3600, task_wh=joules/3600, mean_gpu_w=joules/task_s)
    return summary, power


def published():
    for key in KEYS:
        run, workload, arm = key
        ref = list(audit(DATA, key))[0]
        result, _ = task(DATA / f'maya-power-{run}-{workload.lower()}-{arm}.csv', ref['task_s'])
        require(ref['timed'] == result['timed'] and math.isclose(result['client_tps'], ref['client_tps'])
                and result['task_wh'] >= ref['gpu_wh'], 'changed historical timing or power')
        yield dict(run=run, task=workload, arm=arm, quality=ref['quality'], **result)


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), 'duplicate JSON key')
    return obj


def read_session(path):
    """Local sidecar joins exact work to observed client windows by request index."""
    data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    require(type(data) is dict, 'invalid session')
    for field in ('session', 'model', 'workload', 'fixture', 'profile'):
        require(type(data[field]) is str and data[field].strip(), 'missing session labels')
    require(data['workload'] in ('A1', 'B1', 'Qwen4'), 'unknown workload')
    require(type(data['concurrency']) is int and data['concurrency'] == 1, 'serial sessions only')
    for field in ('unforced', 'quiet', 'complete', 'quality_ok', 'resources_ok', 'profile_verified',
                  'warmup_equal', 'same_environment'):
        require(data.get(field) is True, 'failed or unverified ' + field)
    if data['workload'] in ('A1', 'B1'):
        require(data.get('tools_ok') is True, 'unverified tools')
        if data['workload'] == 'B1':
            require(data.get('tests_ok') is True, 'unverified coding tests')
    positive(data['cpu_s'], 'CPU time required')
    metrics, power = task(path.with_suffix('.csv'), data['task_s'])
    rows = data['requests']
    require(type(rows) is list and len(rows) == len(power), 'request count')
    turns = []
    for row, (idx, _, _, _, _, tokens) in zip(rows, power):
        require(type(row) is dict and type(row['request']) is int and row['request'] == idx, 'request order')
        width = row.get('concurrency', data['concurrency'])
        require(type(width) is int and width == 1, 'overlapping request')
        require(row.get('ok') is True, 'invalid answer or tool step')
        for field in ('prompt', 'cached', 'out', 'turn', 'draft', 'acc', 'rounds'):
            require(type(row[field]) is int and row[field] >= 0, 'invalid counter ' + field)
        require(row['out'] == tokens+1 and row['cached'] <= row['prompt']
                and row['acc'] <= min(tokens, row['draft']) and 0 <= row['rounds'] <= tokens
                and (row['rounds'] > 0 or tokens == 0), 'invalid token or round count')
        for field in ('input_id', 'output_id', 'finish'):
            require(type(row[field]) is str and row[field].strip(), 'missing work evidence')
        if not turns or turns[-1] != row['turn']:
            turns.append(row['turn'])
    expected = {'A1': 4, 'B1': 5}.get(data['workload'], len(turns))
    require(turns == list(range(1, expected+1)), 'incomplete or reordered turns')
    return data, metrics, power


def compare(paths, *, export=False, engine=False):
    """Describe both controls together. Never print labels, token IDs or responses."""
    sessions, metrics, power = zip(*(read_session(p) for p in paths))
    a, b, c = sessions
    require(len({p.resolve() for p in paths}) == 3, 'reused file')
    require(len({x['session'] for x in sessions}) == 3, 'reused session')
    require(a['profile'] == c['profile'] != b['profile'], 'need control / trial / control')
    for k in ('model', 'workload', 'fixture'):
        require(a[k] == b[k] == c[k], 'mixed ' + k)
    diff = {}
    rows = [s['requests'] for s in sessions]
    require(len({len(group) for group in rows}) == 1, 'unequal request counts')
    for i, group in enumerate(zip(*rows, strict=True), 1):
        for key in WORK:
            x, y, z = (r[key] for r in group)
            if x != z:
                diff.setdefault('controls', dict(request=i, field=key))
            elif x != y:
                diff.setdefault('trial', dict(request=i, field=key))
    scope = 'engine' if engine else 'client'
    if engine:
        require(len({'engine_spans' in row for group in rows for row in group}) == 1,
                'mixed sources or partial engine coverage')
        times, layouts = zip(*(engine_times(path, data, readings)
                               for path, data, readings in zip(paths, sessions, power, strict=True)))
        for m, marks in zip(metrics, times, strict=True):
            m.update(engine_metrics(marks))
        for i, (x, y, z) in enumerate(zip(*layouts, strict=True), 1):
            if x != z or x != y:
                side = 'controls' if x != z else 'trial'
                if side not in diff or diff[side]['request'] > i:
                    diff[side] = dict(request=i, field='span_layout')
    else:
        times = [[(i, wait, seconds, n) for i, wait, seconds, _, _, n in p] for p in power]
    result = dict(workload=a['workload'], rate_scope=scope, phases=dict(zip(('A','B','A2'), metrics)),
                  first_difference=diff)
    if diff:
        require(not export, 'unequal work, cannot export')
        return result
    wins = 0
    error = ERROR_S if engine else 0.000010
    for x, y, z in zip(*times, strict=True):
        if y[3]+1 >= 32 and y[2]+2*error < min(x[2], z[2])-1e-10:
            wins += 1
    result['wins_over_both'] = wins
    result['control_spread_pct'] = {}
    result['gain_pct'] = {}
    result['cost_change_pct'] = {}
    for key in ('client_tps', 'median_client_tps') + (('engine_tps','median_engine_tps') if engine else ()):
        x, y, z = (m[key] for m in metrics)
        result['control_spread_pct'][key] = 100*(max(x,z)/min(x,z)-1)
        result['gain_pct'][key] = 100*(y/max(x,z)-1)
    costs = ('first_payload_s', 'median_payload_s', 'task_s', 'task_wh')
    if engine:
        costs += ('first_engine_s', 'median_engine_s')
    for key in costs:
        x, y, z = (m[key] for m in metrics)
        result['cost_change_pct'][key] = 100*(y/min(x,z)-1)
    result['cost_change_pct']['worst_request_ttft'] = max(
        100*(y[1]/min(x[1],z[1])-1) for x,y,z in zip(*power, strict=True))
    result['cost_change_pct']['cpu_s'] = 100*(b['cpu_s']/min(a['cpu_s'],c['cpu_s'])-1)
    if export:
        return aba(sessions, metrics, times, result, error)
    return result


def aba(sessions, metrics, times, result, error):
    """Export a conservative pilot for llmopt without exposing local identity labels."""
    n = metrics[1]['timed']
    policy = dict(mode='measured', min_samples=6, min_wins=(2*n+2)//3,
                  min_gain_pct=3, max_control_spread_pct=3, rounding_tps=0,
                  max_wall_pct=0, max_cpu_pct=0, max_task_pct=0, max_ttft_pct=0,
                  max_gpu_j_pct=0, gpu_scope='phase', required_rate_scope=result['rate_scope'])
    # Short calls stay in work equality, task cost and the all-call latency checks.
    costs = result['cost_change_pct']
    require(max(costs['first_payload_s'], costs['median_payload_s']) <= 1e-10,
            'first or median latency rose over all calls, see --compare')
    if result['rate_scope'] == 'engine':
        require(max(costs['first_engine_s'], costs['median_engine_s']) <= 1e-10,
                'first or median engine latency rose over all calls, see --compare --engine')
    arms = []
    for name, session, m, readings in zip(('A', 'B', 'A2'), sessions, metrics, times):
        samples = []
        for row, (i, wait, seconds, tokens) in zip(session['requests'], readings, strict=True):
            if tokens+1 < 32:
                continue
            # Only reached after comparing the actual fingerprints in all three sessions.
            sample = {k: row[k] for k in ('prompt','cached','out','draft','acc','rounds')}
            # Bound the rate error from two independently rounded timestamps.
            require(seconds > error, 'insufficient timestamp resolution')
            rate = tokens/seconds
            policy['rounding_tps'] = max(policy['rounding_tps'], tokens/(seconds-error) - rate)
            sample.update(case=str(i), input_id=f'i{i}', output_id=f'o{i}', ok=True,
                          ttft_s=wait, tps=rate, wall_s=wait+seconds)
            samples.append(sample)
        arms.append(dict(name=name, samples=samples, cpu_s=session['cpu_s'], task_s=m['task_s'],
                         gpu_j=3600*m['task_wh'], quality_ok=True, complete=True, quiet=True,
                         resources_ok=True))
    return dict(concurrency=1, policy=policy, rate_scope=result['rate_scope'],
                same_environment=True, warmup_equal=True,
                activation_verified=True, arms=arms, workload=result['workload'],
                wins_over_both=result['wins_over_both'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--csv', action='store_true', help='write the historical energy table to stdout')
    group.add_argument('--compare', nargs=3, type=Path, metavar=('A', 'B', 'A2'))
    group.add_argument('--aba', nargs=3, type=Path, metavar=('A', 'B', 'A2'),
                       help='write matched measurements for the llmopt pilot')
    parser.add_argument('--engine', action='store_true',
                        help='use serial engine timestamps for wins and exported rates')
    args = parser.parse_args()
    if args.engine and not (args.compare or args.aba):
        parser.error('--engine requires --compare or --aba')
    if args.compare or args.aba:
        result = compare(args.compare or args.aba, export=bool(args.aba), engine=args.engine)
        print(json.dumps(result, indent=2, allow_nan=False))
        require(not result.get('first_difference'), 'work changed, paired credit withheld')
        return
    rows = serialize(published())
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:
        with TABLE.open() as stream:
            require(list(csv.DictReader(stream)) == rows, 'stale task energy table')
        print('PASS  total GPU energy reconciled across all three serial tasks')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, IndexError) as exc:
        sys.exit(f'FAIL  {exc}')
