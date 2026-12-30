#!/usr/bin/env python3
"""Replay and cross-compile the two optional four-row Qwen4 MTP kernels after 210."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import qwen4_fc210 as fc
from qwen4_fc210 import check, fn, q, sub

PATCH = fc.ROOT / 'qwen4-wave212.patch'
DATA = fc.ROOT.parent / 'docs/data/qwen4-wave212.csv'
FILES = (fc.NH, fc.MTP, fc.MM)
FLAG = 'STRATA_GFX906_FC212'


def overlay(work, env, before, patch=PATCH, files=FILES):
    data = patch.read_bytes()

    def apply(*options):
        return sp.check_output(['git', 'apply', '--no-index', '--whitespace=error-all', *options, '-'],
                               input=data, env=env, cwd=work)

    paths = [line.split('\t')[-1] for line in apply('--numstat').decode().splitlines()]
    check(paths == ['engine/' + p for p in files], 'projection patch scope')
    ids = re.findall(rb'^index ([a-f0-9]{40})\.\.([a-f0-9]{40}) 100644$', data, re.M)

    def verify(expected):
        seen = [(work / 'engine' / p).read_bytes() for p in files]
        check([fc.blob(raw).encode() for raw in seen] == [pair[expected] for pair in ids], 'paired sources')
        return dict(zip(files, (raw.decode() for raw in seen)))

    apply('--check')
    apply()
    new = verify(1)
    apply('-R')
    check(verify(0) == {k: before[k] for k in files}, 'projection patch reversal')
    apply()
    check(new == verify(1), 'paired reapplication')
    return {**before, **new}, apply


def extract(work, original, new):
    fc.extract(work, original, new)
    m = new[fc.MM]
    (work / 'tile212.inc').write_text(fn(m, 'int fc212_tile()') + '\n')
    k = fn(m, 'template<int Tile>\n__launch_bounds__(128)\n__global__ void fc212_kernel(')
    k = sub(k, '__global__ void', 'Lane')
    k = sub(k, '__shfl_xor(v, off, 64)', 'co_await shuffle(v, off, 64)')
    # The CPU model has no instruction scheduler or mixed-precision contraction.
    check(k.count('__builtin_amdgcn_sched_barrier(0);') == 2, 'expected compiler scheduling hints')
    k = k.replace('__builtin_amdgcn_sched_barrier(0);', '(void)0;')
    k = sub(k, 'asm("" : "+v"(dx));', 'static_assert(std::is_same_v<decltype(dx), float>);')
    (work / 'kernel212.inc').write_text(k + '\n')
    launch = fn(m, 'void native_fc212_hidden(')
    for tile in (2, 8):
        launch = sub(launch, f'fc212_kernel<{tile}><<<512, 128, 0, s>>>(w, x, y)',
                     f'record212<{tile}>(512, 128, 0, s, w, x, y)')
    (work / 'launch212.inc').write_text(launch + '\n')


def table():
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))
    check([r['case'] for r in rows] == ['original', 'fc210', 'pair2', 'pair8'], 'expected four comparisons')
    for row, cols, tile in zip(rows, (8, 16, 16, 16), (0, 0, 2, 8)):
        check(int(row['columns']) == cols and int(row['tile']) == tile, 'wrong schedule')
        check(int(row['launches']) == 32 // cols and int(row['weight_bytes']) == (16 // cols) * 2048 * 64 * 34,
              'wrong launch or weight count')
        check(re.fullmatch('[a-f0-9]{64}', row['isa_sha256']), 'ISA hash')
        if not tile:
            check((int(row['text_bytes']), int(row['vgpr']), int(row['sgpr']), row['isa_sha256']) == fc.RESOURCES[cols],
                  'baseline mismatch')
    check([int(r['vgpr']) for r in rows] == [63, 127, 62, 82] and
          [int(r['vm_waits']) for r in rows] == [13, 17, 16, 8], 'published resources')
    return rows


def verify(tool, control, trial):
    from maya_ack177 import fetch_records
    base, new = (fetch_records(tool, co) for co in (control, trial))
    added = set(new) - set(base)
    check(len(base) == 2152 and len(added) == 2 and all(r == new.get(k) for k, r in base.items()),
          'previous kernel or resource drift')
    for row in table():
        cols, tile = int(row['columns']), int(row['tile'])
        if tile:
            key, = [k for k in added if f'fc212_kernelILi{tile}EE' in k]
        else:
            key, = [k for k in base if 'native_mmvq_wave_kernel' in k and f'Q80BlockELi8EEELi{cols}ELi2ELi2' in k]
        record = new[key]
        check(record['sha256'] == row['isa_sha256'] and record['kernarg_segment_size'] == (24 if tile else 32),
              'kernel or argument drift')
        check(not any(record[k] for k in ('group_segment_fixed_size', 'private_segment_fixed_size',
                                          'vgpr_spill_count', 'sgpr_spill_count')), 'spills or scratch')
        assembly = tool('llvm-objdump', '-d', '--disassemble-symbols=' + key, trial)
        counts = [assembly.count(op) for op in ('vmcnt', 'lgkmcnt', 'v_dot4_i32_i8', 'op_sel_hi:[1,0,0]',
                                                'v_cvt_f32_f16', 'v_fmac_f32', 'ds_bpermute_b32', 'v_add_f32', 's_barrier')]
        check(counts[2:] == [4*cols, 2*cols, cols, 2*cols, 12*cols, 12*cols, 0], 'dot, scale or reduction sites')
        check([record['text_bytes'], record['vgpr_count'], record['sgpr_count'], *counts[:2]] ==
              [int(row[k]) for k in ('text_bytes', 'vgpr', 'sgpr', 'vm_waits', 'lgkm_waits')], 'static counters')
    print('PASS  three FC210 objects reproduced when disabled and 2152 original kernels unchanged with two additions')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', type=Path)
    args = parser.parse_args()
    table()
    if not args.strata:
        check(not (args.inputs or args.clang or args.sanitize), 'provide --strata')
        return
    check(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp / 'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        with scoped.dict(q.head.BLOBS, {fc.GEN: fc.GEN_OID}):
            q.head.restore(args.strata.resolve(), work, env)
        original, before, _ = fc.stage(work, env)
        new, apply = overlay(work, env, before)
        extract(work, original, new)
        cpu = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'GIT_'))}
        cpu.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / 'modules'))
        fc.run(work, cpu, cpu.get('CXX', 'clang++'), args.sanitize, original, new, 64, paired=True)
        if args.inputs:
            fc.build(tmp, work, env, cc, args.inputs.resolve(), apply, verify_pair=verify)


if __name__ == '__main__':
    main()
