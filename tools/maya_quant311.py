#!/usr/bin/env python3
"""Check optional SIMD Q8_K conversions using the pinned Maya and ggml sources."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import statistics
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_zero310 as zero
from maya_cpu_offline import DATA, TOOLS, require

PATCH = TOOLS/'maya-quant311.patch'
FILE = Path('src/ds4/ds4_iq_cpu.cpp')
ORIGINAL = '8d0f3fe00f768929979133ff8deca4c24454b7efcaafb511e37071e07a4ddcd5'
FIXED = 'ae6d3f329cbd370d9652292f715aef2227e419be9ce85a2ca53c38b41d38f3aa'
DEFINE = 'DS4_TEST_QUANT311'
COUNTS = 'PASS  fast=75524 ties=65280 boundaries=390144 fallbacks=2560 row_blocks=231'
SIZES = (1, 2, 3, 4, 9, 20)
ARMS = ('base', 'quant311')
CPU = DATA/'maya-quant311-cpu.csv'
LINK = DATA/'maya-quant311-linux.csv'
ROUNDING = {'separate':'5f0962126990dedd27d0b720446d6b9789238e98dd96608fbceadf8f87f8ed38',
            'fused':'39cb4f02fd631bca6e4a7c8dffd2e490956e30359047ad3aa8022e2c35be6ace'}


def overlay(maya, env, reverse=False):
    zero.host_patch(maya, env, FILE, PATCH, ORIGINAL, FIXED, reverse)


def summarize(text):
    rows = list(csv.DictReader(text.splitlines()))
    require(len(rows) == len(SIZES)*32, 'incomplete timing series')
    result = []
    pos = 0
    for blocks in SIZES:
        calls = 64*(960//blocks)
        a, b = [], []
        for pair in range(16):
            for order in range(2):
                arm = order ^ (pair & 1)
                row = rows[pos]
                pos += 1
                ns = int(row['elapsed_ns'])
                require(ns > 0 and row == dict(blocks=str(blocks), round=str(pair), order=str(order),
                        arm=ARMS[arm], rows=str(calls), elapsed_ns=str(ns)), 'invalid sample or order')
                (a, b)[arm].append(ns/calls)
        median = statistics.median
        ratios = [x/y for x, y in zip(a, b)]
        result.append(dict(blocks=blocks, values=blocks*256, calls_per_batch=calls,
                           base_ns=f'{median(a):.2f}', quant311_ns=f'{median(b):.2f}',
                           paired_ns_saved=f'{median(x-y for x, y in zip(a, b)):.2f}',
                           paired_speedup=f'{median(ratios):.3f}', min_speedup=f'{min(ratios):.3f}',
                           faster_pairs=sum(x>1 for x in ratios)))
    return result


def exercise(root, opt):
    env = zero.stage(root, opt.maya, opt.llama)
    env.pop(DEFINE, None)
    overlay(root/'maya', env)
    shutil.copyfile(TOOLS/'maya_quant311.cpp', root/'maya_quant311.cpp')

    def run(*cmd):
        sp.run(cmd, check=True, env=env, cwd=root, stdout=sys.stderr, timeout=600)

    run('cmake', '-S', '.', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release',
        '-DFETCHCONTENT_FULLY_DISCONNECTED=ON', '-DQUANT311=ON')

    selected = opt.expect_rounding
    def unit(mode, switch):
        nonlocal selected
        args = [root/'build/quant311', mode]
        use = env if switch is None else dict(env, **{DEFINE: switch})
        proc = sp.run(args, cwd=root, env=use, timeout=180, text=True, capture_output=True)
        print(proc.stderr, end='', file=sys.stderr, flush=True)
        if proc.returncode == 77 and switch == '1' and not (opt.require_native or opt.time or selected):
            return None
        proc.check_returncode()
        if switch == '1':
            require(COUNTS in proc.stderr.splitlines(), 'missing block parity checks')
            seen = [name for name in ('separate','fused') if
                    f'PASS  rounding={name} separate=70 fused=71 rejected=4' in proc.stderr.splitlines()]
            require(len(seen)==1 and selected in (None,seen[0]), 'missing or changed rounding mode')
            selected = seen[0]
        return proc.stdout

    reference = None
    for fixed in (False, True):
        if fixed:
            zero.overlay(root/'llama', env)
        run('cmake', '--build', 'build', '--target', 'check311', '-j', str(opt.jobs))
        if unit('check', '1') is None:
            print('SKIP  requires AVX2 with FMA or AArch64 NEON', file=sys.stderr)
            return
        for switch in (None, '', '0', '01', 'true', '1 '):
            unit('off', switch)
        for switch in ('0', '1'):
            name = ('zero310' if fixed else 'base')+'-'+switch
            _, sample = zero.snapshot(root, dict(env, **{DEFINE: switch}), 'projections311', name, fixed)
            if reference is None:
                reference = sample
            require(sample == reference, 'quantization or projection changed with '+name)
            print('PASS ', name, len(sample), 'identical bytes', file=sys.stderr, flush=True)
    zero.overlay(root/'llama', env, reverse=True)
    if opt.time:
        # Keep both timed arms on the original ggml library.
        run('cmake', '--build', 'build', '--target', 'quant311', '-j', str(opt.jobs))
        raw = unit('time', '1')
        summarize(raw)
    overlay(root/'maya', env, reverse=True)
    if opt.time:
        sys.stdout.write(raw)


def emit(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def rounding_table():
    rows = []
    for mode, digest in ROUNDING.items():
        file = DATA/f'maya-round314-{mode}.csv'
        require(sha256(file.read_bytes()).hexdigest()==digest, 'changed rounding samples')
        rows.extend(dict(rounding=mode, **r) for r in summarize(file.read_text()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--jobs', type=int, default=3, choices=range(1, 9))
    parser.add_argument('--time', action='store_true', help='also time the local CPU and print paired samples')
    parser.add_argument('--require-native', action='store_true', help='fail on unsupported CPUs')
    parser.add_argument('--expect-rounding', choices=('separate','fused'), help='require this linked ggml rounding mode')
    parser.add_argument('--rounding-table', action='store_true', help='summarize the two compiler builds')
    parser.add_argument('--summary', type=Path, help='summarize one raw timing CSV without compiling')
    parser.add_argument('--linux', action='store_true', help='cross-link only, with the pinned Linux inputs')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--link-inputs', type=Path)
    parser.add_argument('--reuse-block', type=Path)
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    require(bool(opt.maya) == bool(opt.llama), 'supply both pinned repositories')
    require(not (opt.time or opt.require_native or opt.expect_rounding) or (opt.maya and not opt.linux),
            'need a host build')
    require(not opt.summary or not opt.maya, 'summarize an existing series separately')
    require(not opt.rounding_table or not (opt.summary or opt.maya), 'summarize the compiler builds separately')
    require(not (opt.inputs or opt.link_inputs or opt.reuse_block) or opt.linux, 'build inputs require --linux')
    require(sha256(PATCH.read_bytes()).hexdigest() ==
            '5350b00554e935409cc8e207606427584c06b959bc973bd94de7cc4d2a530068', 'patch digest mismatch')
    if opt.linux:
        require(opt.maya and opt.inputs and opt.link_inputs, 'supply source and Linux inputs')
        with tempfile.TemporaryDirectory() as name:
            emit(zero.link_host(Path(name).resolve(), opt, 'maya', FILE, overlay, 'quant311', DEFINE))
    elif opt.maya:
        with tempfile.TemporaryDirectory() as name:
            exercise(Path(name).resolve(), opt)
    elif opt.summary:
        emit(summarize(opt.summary.read_text()))
    elif opt.rounding_table:
        emit(rounding_table())
    else:
        require(sha256(CPU.read_bytes()).hexdigest() ==
                '5e6f55e3dd5e2c69d5f08ce3d7774a49d9bdf9bb01588fa57d3d7eea0842902b', 'CPU sample mismatch')
        require(sha256(LINK.read_bytes()).hexdigest() ==
                '664cd3bd93a22314ea0d33a93fff7e07f8565c5c1225532096487478169e7c8a', 'link table mismatch')
        emit(summarize(CPU.read_text()))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, sp.SubprocessError) as err:
        sys.exit('FAIL  '+str(err))
