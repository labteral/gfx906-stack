#!/usr/bin/env python3
"""Check the alternative 32-lane projection after Qwen4 trials 210 and 216."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_fc210 as fc
import qwen4_mixed216 as mix
from qwen4_fc210 import check

PATCH = fc.ROOT / 'qwen4-half221.patch'
DATA = mix.DATA.with_name('qwen4-half221.csv')


def table():
    with DATA.open() as stream:
        counts = [{k: v if k in ('case', 'isa_sha256') else int(v) for k, v in r.items()}
                  for r in csv.DictReader(stream)]
    parent = mix.table()[-1]
    check([r['case'] for r in counts] == ['mixed', 'halves'], 'reduction pair')
    for r, halves in zip(counts, (1, 2)):
        size = 2048*64
        check(r['lanes_per_row'] == halves*16 and r['threads'] == 128 and
              r['blocks']*r['threads'] == 2048*r['lanes_per_row'], 'launch coverage')
        check(r['weight_payload'] == size*34 and r['lane_weight_bytes'] == size*(32+halves*2) and
              r['activation_bytes'] == size*(12*32+4*(8*halves+4)), 'scale and byte counts')
        check(r['swizzles_per_wave'] == (52 if halves == 1 else 42) and
              re.fullmatch('[a-f0-9]{64}', r['isa_sha256']), 'shuffle counts or digest')
    check(all(str(counts[0][k]) == parent[k] for k in ('vgpr', 'sgpr', 'code_bytes', 'vm_waits', 'lgkm_waits',
                                                       'isa_sha256')), 'original projection')
    check([counts[1][k] for k in ('vgpr', 'sgpr', 'code_bytes', 'vm_waits', 'lgkm_waits')] ==
          [47, 18, 2376, 22, 35] and counts[1]['isa_sha256'] != counts[0]['isa_sha256'], 'new projection')
    check([r['swizzles_per_wave']*r['blocks']*r['threads']//64 for r in counts] == [26624, 43008],
          'cross-lane instructions per call')
    return counts


def verify(tool, control, trial, narrow):
    from maya_ack177 import fetch_records
    base, new, tail = (fetch_records(tool, co) for co in (control, trial, narrow))
    old, = set(base)-set(new)
    added, = set(new)-set(base)
    check('fc216_kernel' in old and 'fc221_kernel' in added and len(base) == len(new) == 2153 and
          len(tail) == 33 and all(v == new[k] for k, v in base.items() if k != old), 'kernel coverage or drift')
    # The integer exchange has two static sites in the four-step loop.
    ops = ('v_dot4_i32_i8', 'op_sel_hi:[1,0,0]', 'op_sel_hi:[0,1,0]', 'v_cvt_f32_f16',
           'v_fmac_f32', 'v_mul_f32', 'ds_swizzle_b32', 'ds_bpermute_b32', 'v_add_f32', 's_barrier')
    cases = [(control, old, base[old], [96, 8, 4, 12, 32, 4, 52, 0, 58, 0], 26, 12),
             (trial, added, new[added], [48, 8, 2, 10, 16, 2, 36, 0, 38, 0], 13, 10)]
    for row, (co, key, info, expected, loads, scales) in zip(table(), cases):
        check(info['sha256'] == row['isa_sha256'] and info['kernarg_segment_size'] == 24, 'ISA or arguments')
        check(not any(info[k] for k in ('group_segment_fixed_size', 'private_segment_fixed_size',
                                         'vgpr_spill_count', 'sgpr_spill_count')), 'spills or scratch')
        assembly = tool('llvm-objdump', '-d', '--disassemble-symbols='+key, co)
        check([assembly.count(op) for op in ops] == expected, 'signed dot, conversion, FMA or cross-lane drift')
        check(assembly.count('global_load_dwordx4') == loads and
              len(re.findall(r'\bglobal_load_dword\b', assembly)) == scales and
              assembly.count('global_load_ushort') == 1, 'vector and scale loads')
        check([info['text_bytes'], info['vgpr_count'], info['sgpr_count'],
               assembly.count('vmcnt'), assembly.count('lgkmcnt')] ==
              [row[k] for k in ('code_bytes', 'vgpr', 'sgpr', 'vm_waits', 'lgkm_waits')], 'static counters')
    print('PASS  2152 unchanged native kernels, one replacement, four disabled objects identical to FC216')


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
        print('PASS  Qwen4 half-block projection counters and baseline')
        return
    check(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp/'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env, original, before, _ = mix.stage(tmp, work, args.strata, cc)
        new, apply = mix.overlay(work, env, before, PATCH, [fc.MM])
        mix.extract(work, env, original, new, halves=True)
        cpu = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'GIT_'))}
        cpu.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / 'modules'))
        fc.run(work, cpu, cpu.get('CXX', 'clang++'), args.sanitize, original, new, 64, mixed=True, halves=True)
        if args.inputs:
            fc.build(tmp, work, env, cc, args.inputs.resolve(), apply, verify_mixed=verify, halves=True)


if __name__ == '__main__':
    main()
