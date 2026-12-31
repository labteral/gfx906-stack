#!/usr/bin/env python3
"""Measure SIMD Q8_K conversion inside complete, single-window Maya CPU expert calls."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_calls256 as calls
import maya_cpu_offline as cpu
import maya_quant311 as trial
import maya_zero310 as zero
from maya_cpu_offline import DATA, TOOLS, require, slice_code

ARMS = ('stock', 'quant311')
PROFILE = ('fan-21', 'fan-1', 'fan-31', 'mixed')
TABLE = DATA/'maya-quant312-cpu.csv'


def prepare(root, maya, llama, jobs):
    env = zero.stage(root, maya, llama)
    trial.overlay(root/'maya', env)
    source = root/'maya/src/ds4'
    raw = (source/'ds4_model.cu').read_bytes()
    cpu.lane_files(root, raw, source, False)
    body = slice_code(raw.decode(), '    void cpu_experts_iq(', '    // ... a layer of both (MXFP4')
    (root/'original.inc').write_text(body)
    # The included ds4_iq_cpu.cpp already provides ds4_gguf_cpu.hpp.
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Variant : Host {',1)[0]
    host = calls.lane.modified(host, '#include "ds4_gguf_cpu.hpp"', '')
    (root/'host312.inc').write_text(host)
    data = (TOOLS/'maya_cpu_native.cpp').read_text()
    weights = slice_code(data, 'struct Native {', '    void test(')+'};\n'
    (root/'weights312.inc').write_text(calls.weights(weights))
    loop = (TOOLS/'maya_calls256.hpp').read_text()
    (root/'loop312.inc').write_text(slice_code(loop, '    m.down_size=td==16?66:50;',
                                               '    assert(std::fflush(stdout)==0 && fma'))
    # Compile a separate counter build. Never time it.
    key = 'if (quant311::block(x+256*j, y[j], mode)) continue;'
    audit = calls.lane.modified((source/'ds4_iq_cpu.cpp').read_text(), key,
        'if (quant311::block(x+256*j, y[j], mode)) { blocks312.fetch_add(1, std::memory_order_relaxed); continue; }')
    (root/'audit312.inc').write_text(audit)
    for name in ('maya_banks.hpp', 'maya_quant312.cpp'):
        shutil.copyfile(TOOLS/name, root/name)
    for cmd in (['cmake', '-S', '.', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release',
                 '-DFETCHCONTENT_FULLY_DISCONNECTED=ON', '-DQUANT312=ON'],
                ['cmake', '--build', 'build', '--target', 'check312', '-j', str(jobs)]):
        sp.run(cmd, check=True, env=env, cwd=root, stdout=sys.stderr, timeout=600)
    return env


def settings(case, arm):
    _, flow, tickets, split = calls.SCHEDULES[case.schedule]
    return dict(DS4_IQ1S_ROWS='1', DS4_IQ_OWN='1', DS4_IQ_AVX2='1', DS4_FAST_IQ1S='0', DS4_FAST_IQ2XXS='0',
                DS4_CPU_FLOW=str(flow), DS4_LANE_XQ=str(tickets), DS4_LANE_PAR_QUANT=str(split),
                DS4_TEST_QUANT311=str(ARMS.index(arm)))


def inspect(case, arm, passes, energy, lines, raw, audit):
    inputs, slots = calls.LAYOUTS[case.layout]
    n = passes or case.banks
    on = ARMS.index(arm)
    pattern = (rf'calls312 layout={case.layout} workers={case.workers} banks={case.banks} td={case.td} '
               rf'calls={n} slots={slots} inputs={inputs} jobs={case.jobs*n} own=([01]) active={on} '
               r'ns=(\d+) uj=(\d+)')
    rows = [line for line in lines if line.startswith('calls312')]
    m = re.fullmatch(pattern, rows[0]) if len(rows)==1 else None
    require(m, 'wrong dispatch or schedule for '+str(case)+' '+str(rows))
    count = on*case.banks*3*(inputs*20+slots*9)
    counters = [line for line in lines if line.startswith('audit312')]
    require(counters == ([f'audit312 blocks={count}'] if audit else []) and not (audit and passes),
            'wrong fast block count or timed an instrumented path')
    own, ns, uj = map(int, m.groups())
    require((ns>=10_000_000 if passes else ns==0) and (uj>0 if energy else uj==0),
            'clock interval below 10 ms or unexpected energy counter')
    require(len(raw)==(case.banks+1)*case.size, 'partial output')
    unique = {raw[j*case.size:(j+1)*case.size] for j in range(case.banks)}
    require(len(unique)==case.banks and raw[-case.size:]==raw[-2*case.size:-case.size],
            'duplicated bank or changed last call')
    reader = [line for line in lines if line.startswith('reader312')]
    fma = re.fullmatch(r'reader312 fma=([0-3])',reader[0]) if len(reader)==1 else None
    if platform.machine().lower() in ('x86_64','amd64'):
        require(fma, 'missing x86 reader setting')
    else:
        require(not reader and not own, 'unexpected x86 reader setting')
    return ('maya-'+fma[1] if own else 'ggml'), ns, uj


def exercise(root, env, case, passes=0, zone=None, limit=None):
    ref = mode = None
    exe = root/'build/quant312'

    def run(arm, n=0, audit=False):
        nonlocal ref, mode
        z = zone if n and zone is not None else -1
        args = [arm, case.layout, case.workers, case.banks, case.td, n, z]
        p = sp.run([root/'build/audit312' if audit else exe, *map(str,args)], cwd=root,
                   env={**env, **settings(case,arm)}, capture_output=True, timeout=300)
        lines = p.stderr.decode(errors='replace')
        require(p.returncode!=77, 'native Q8_K route unavailable')
        require(p.returncode==0, 'CPU call failed\n'+lines[-1024:])
        own, ns, uj = inspect(case, arm, n, z>=0, lines.splitlines(), p.stdout, audit)
        require(z<0 or (limit and 0<uj<limit), 'energy counter range')
        require(mode in (None, own), 'IQ1_S reader changed')
        mode = own
        if ref is None:
            ref = p.stdout
        require(p.stdout == ref, 'different quantized banks, outputs or guards')
        return ns, uj

    for audit in (True, False):
        for arm in ARMS:
            run(arm, audit=audit)
    print(f'PASS  {case.layout} {case.schedule} banks={case.banks} workers={case.workers} td={case.td} '
          f'rows={mode} bytes={len(ref)}', file=sys.stderr, flush=True)
    if not passes:
        return ''
    binary = sha256(exe.read_bytes()).hexdigest()
    series = [[run(arm,passes) for arm in (*ARMS, ARMS[0])] for _ in range(9)]
    require(binary==sha256(exe.read_bytes()).hexdigest(), 'executable changed during timing')
    return calls.report(case, 'quant311', passes, zone, mode,
                        sha256(ref).hexdigest(), binary, series, pair=ARMS,
                        selector={'host': platform.machine().lower()})



def profile():
    for td in (19,16):
        for shape in PROFILE:
            yield calls.Case(shape,4,1,td,'serial')
        yield calls.Case('fan-21',1,1,td,'serial')
        yield calls.Case('fan-21',4,4,td,'serial')


def measure(root, env, cases, passes, zone=None, limit=None):
    data = []
    for case in cases:
        out = exercise(root, env, case, passes, zone, limit)
        lines = out.rstrip().splitlines()
        require(len(lines)==10 and (not data or lines[0]==data[0]), 'inconsistent sample format')
        data.extend(lines[1:] if data else lines)
        print('DONE ', case, file=sys.stderr, flush=True)
    return '\n'.join(data)+'\n'



def matrix():
    for td in (19,16):
        for schedule in calls.SCHEDULES:
            for shape in PROFILE:
                yield calls.Case(shape,4,1,td,schedule)
        yield calls.Case('fan-21',1,1,td,'serial')
        yield calls.Case('fan-21',4,4,td,'serial')


def pool_cases():
    # Compare real pool sizes. Keep the row reader, grouping and ticket schedule fixed.
    for td in (19, 16):
        for layout in (*PROFILE, 'fan-3221'):
            yield layout, 1, td
        yield 'fan-21', 4, td


def pool_check(root, env):
    """New process for each arm. Stock Q8_K only. Compare full scratch and outputs."""
    exe = root / 'build/quant312'
    digest = sha256(exe.read_bytes()).digest()
    checked = jobs = snapshots = total = 0
    for layout, banks, td in pool_cases():
        reference = None
        for workers in (15, 12, 15):
            case = calls.Case(layout, workers, banks, td, 'serial')
            p = sp.run([exe, 'stock', layout, str(workers), str(banks), str(td), '0', '-1'],
                       env={**env, **settings(case, 'stock')}, cwd=root, capture_output=True, timeout=300)
            lines = p.stderr.decode(errors='replace')
            require(p.returncode == 0, 'pool check failed\n' + lines[-1024:])
            reader, _, _ = inspect(case, 'stock', 0, False, lines.splitlines(), p.stdout, False)
            current = (reader, p.stdout)
            if reference is None:
                reference = current
            else:
                require(reference == current, f'changed CPU reader or bytes with {case}')
        checked += 1
        jobs += case.jobs * banks
        snapshots += banks + 1
        total += len(reference[1])
        print(f'PASS  pool319 {layout} banks={banks} td={td} rows={reader} '
              f'jobs={case.jobs*banks} bytes={len(reference[1])}', file=sys.stderr)
    require(digest == sha256(exe.read_bytes()).digest(), 'pool executable changed')
    print(f'PASS  pool319 15/12/15 cases={checked} jobs={jobs} snapshots={snapshots} bytes={total}',
          file=sys.stderr)


def summarize(raw, recorded=False):
    from statistics import median
    rows = list(csv.DictReader(raw.splitlines()))
    require(rows and len(rows)%9==0, 'incomplete brackets')
    result, cases, binaries = [], [], set()
    for pos in range(0,len(rows),9):
        group = rows[pos:pos+9]
        r = group[0]
        case = calls.Case(r['layout'],int(r['workers']),int(r['banks']),
                          {'IQ1_S':19,'IQ2_XXS':16}[r['down']],r['schedule'])
        cases.append(case)
        n = int(r['calls_per_arm'])
        require(case.layout in calls.LAYOUTS and case.schedule in calls.SCHEDULES and
                1<=case.workers<=64 and case.banks in (1,4) and n in (64,256), 'invalid case')
        zone = int(r['rapl_zone']) if r['rapl_zone'] else None
        require(zone is None or 0<=zone<256, 'invalid RAPL zone')
        require(r['host'] in ('arm64','aarch64','x86_64','amd64') and
                (r['iq1_path']=='ggml' or (r['host'] in ('x86_64','amd64') and
                                         re.fullmatch(r'maya-[0-3]',r['iq1_path']))), 'unknown reader')
        for field in ('output_sha256','binary_sha256'):
            require(re.fullmatch('[a-f0-9]{64}',r[field]), 'missing digest')
        binaries.add(r['binary_sha256'])
        series = [[(int(row[arm+'_ns']),int(row[arm+'_uj'] or 0))
                   for arm in ('before','trial','after')] for row in group]
        require(all(ns>=10_000_000 for sample in series for ns,_ in sample), 'short batch')
        text = calls.report(case,'quant311',n,zone,r['iq1_path'],r['output_sha256'],r['binary_sha256'],
                            series,pair=ARMS,selector={'host':r['host']})
        require(list(csv.DictReader(text.splitlines()))==group, 'sample, identity or verdict mismatch')
        if recorded:
            require(r['host']=='arm64' and n==64 and zone is None and r['iq1_path']=='ggml',
                    'unexpected recorded profile')
        control = median(sample[i][0] for sample in series for i in (0,2))/n
        test = median(sample[1][0] for sample in series)/n
        inputs, slots = calls.LAYOUTS[case.layout]
        result.append(dict(layout=case.layout,down=r['down'],workers=case.workers,banks=case.banks,
                           schedule=case.schedule,blocks=20*inputs+9*slots,
                           control_us=f'{control/1000:.2f}',trial_us=f'{test/1000:.2f}',
                           wins=r['wins'],spread_pct=r['time_spread_pct'],
                           gain_pct=r['median_throughput_gain_pct'],verdict=r['time_verdict']))
    require(len(binaries)==1 and len(cases)==len(set(cases)), 'changed binary or duplicate case')
    if recorded:
        require(cases==list(profile()), 'missing or reordered case')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path)
    parser.add_argument('--llama',type=Path)
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,9))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--summary',type=Path,help='check and summarize an existing series')
    mode.add_argument('--matrix',action='store_true',help='check all fixture cases without timing')
    mode.add_argument('--time-suite',action='store_true',help='measure the 12 published CPU shapes')
    mode.add_argument('--time',action='store_true',help='measure one complete CPU shape')
    parser.add_argument('--pool-check',action='store_true',help='check 15/12/15 stock CPU pools without timing')
    parser.add_argument('--layout',choices=calls.LAYOUTS)
    parser.add_argument('--workers',type=int,choices=range(1,65))
    parser.add_argument('--banks',type=int,choices=(1,4))
    parser.add_argument('--down',type=int,choices=(16,19))
    parser.add_argument('--schedule',choices=calls.SCHEDULES)
    parser.add_argument('--passes',type=int,choices=(64,256))
    parser.add_argument('--rapl-zone',type=int)
    opt = parser.parse_args()
    require(bool(opt.maya)==bool(opt.llama), 'supply both pinned repositories')
    timing = opt.time or opt.time_suite
    single = opt.layout or opt.workers or opt.banks or opt.down or opt.schedule
    require(not opt.pool_check or (opt.maya and not (opt.summary or single or timing)),
            'pool check needs the pinned repositories and its own fixed cases')
    require(not single or (opt.maya and not (opt.matrix or opt.time_suite)), 'choose one custom case')
    require(not (timing or opt.matrix) or opt.maya, 'source repositories required')
    require(not (opt.passes or opt.rapl_zone is not None) or timing, 'counters require timing')
    if opt.summary:
        require(not opt.maya, 'summarize the existing series separately')
        trial.emit(summarize(opt.summary.read_text()))
        return
    if not opt.maya:
        require(sha256(TABLE.read_bytes()).hexdigest() ==
                '0a626f092bf7686fbdfa83d3b05f718bd9e033298539bff3988bfded9c6e0f65', 'changed CPU samples')
        trial.emit(summarize(TABLE.read_text(),True))
        return
    if opt.matrix or opt.time_suite:
        cases = list(matrix() if opt.matrix else profile())
    else:
        cases = [calls.Case(opt.layout or 'fan-21',opt.workers or 4,opt.banks or 1,
                            opt.down or 19,opt.schedule or 'serial')]
    limit = None
    if timing:
        if opt.rapl_zone is not None:
            require(platform.system()=='Linux' and platform.machine().lower() in ('x86_64','amd64'),
                    'package energy needs Linux x86-64')
            limit = calls.package(opt.rapl_zone,os.sched_getaffinity(0))
        allowed = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
        require(allowed and allowed>=max(c.workers for c in cases), 'insufficient CPUs for timing')
    with tempfile.TemporaryDirectory() as name:
        root = Path(name).resolve()
        env = prepare(root,opt.maya,opt.llama,opt.jobs)
        if timing:
            raw = measure(root,env,cases,opt.passes or 64,opt.rapl_zone,limit)
            summarize(raw)
        elif opt.matrix or not opt.pool_check:
            for case in cases:
                exercise(root,env,case)
        if opt.pool_check:
            pool_check(root,env)
        trial.overlay(root/'maya',env,reverse=True)
    if timing:
        sys.stdout.write(raw)


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,sp.SubprocessError) as err:
        sys.exit('FAIL  '+str(err))
