#!/usr/bin/env python3
"""Check packed Q8_1 activation copies in the Strata IQ4_XS gate and up kernel."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-rows275.patch'
TABLE = ROOT / 'docs/data/qwen4-rows275.csv'
TRIAL = 'd61b60e9c580dfbede7718c2cf3f5f509df1aa56'
FLAG = 'STRATA_TEST_ROWS275'
GUARD = iq.GUARD.replace(iq.FLAG, FLAG)


def restore(work, repo, env):
    base, trial, apply = iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD, occurrences=1)
    hdr = work / 'engine/include/strata/quant/strata-quant-common.h'
    require('static_assert(sizeof(block_q8_1) == 36,' in hdr.read_text(), 'Q8_1 size')

    def snippet(src):
        body = between(src, ' native_gu_fused_kernel(', '\n}\n')
        parts = body.split('__syncthreads();')
        require(len(parts) == 4 and 'sx_raw' in parts[1], 'staging boundaries')
        return parts
    before, after = snippet(base), snippet(trial)
    require(before[0] == after[0] and before[2:] == after[2:], 'scope')
    return before[1], after[1], apply


def replay(work, original, trial, sanitize, *, down=False):
    flag = 'STRATA_TEST_OUT277' if down else FLAG
    prefix = f'#define __gfx906__ 1\n#define STRATA_HIP_GFX906 1\n#define {flag} 1\n'

    def func(name, body):
        if down:
            return f'''template<int TD, int NT, bool SKIP_HOT, bool NV16_SUB8, bool HALO_SUB512>
void {name}(int *sh_raw, const block_q8_1 *hq, const int *, int hb, int c0, int cn, int tid) {{
{body}
}}
'''
        return f'''template<int TG, int NT, bool SKIP_HOT, bool NV64_SUB16, bool SUB16_64>
void {name}(int *sx_raw, const block_q8_1 *xq, const int *ent_tok, int xb, int c0, int cn, int tid) {{
{body}
}}
'''
    source = Path(__file__).with_name('qwen4_rows275.cpp').resolve()
    opt = ['-std=c++17', '-O2', '-I', work]
    if sanitize:
        opt += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = work / 'rows275'
    cases = [(trial, 0), (trial.replace('3 * sizeof(int)', '2 * sizeof(int)'), 2),
             (trial.replace('src + i * 3', 'src + (i ? i-1 : 0) * 3'), 4),
             (trial.replace('i += NT)', 'i += NT-1)', 1), 3)]
    for body, expected in cases:
        unit = prefix + func('original', original) + func('candidate', body)
        unit += func('instrumented', body.replace('__builtin_memcpy', 'record'))
        (work / 'rows275.inc').write_text(unit)
        sp.run([os.environ.get('CXX', 'c++'), *opt, source, '-o', exe], cwd=work, check=True)
        status = sp.run([exe], cwd=work).returncode
        require(status == expected, f'{flag} expected {expected}, got {status}')
    print('PASS  short copy, stale source and duplicate writer rejected', flush=True)


def wave_loads(xb=64):
    """Issue counts for one input position. Each 64-lane wave advances by 256 threads."""
    data = []
    for words in (1, 3):
        waves, seen = [], set()
        for wave in range(4):
            loads = 0
            for start in range(64*wave, 9*xb//words, 256):
                loads += 1
                for i in range(start, min(start+64, 9*xb//words)):
                    for j in range(i*words, (i+1)*words):
                        require(j not in seen, 'duplicate word')
                        seen.add(j)
            waves.append(loads)
        require(seen == set(range(9*xb)), 'incomplete coverage')
        data.append(waves)
    return data


def check_asm(tool, co, packed):
    body = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + iq.TARGET, co)
    parts = body.split('s_barrier')
    require(len(parts) == 4, 'synchronization layout')
    header, stage = parts[:2]
    bound, step = ('s33', 3) if packed else ('s38', 9)
    for op in (f's_mul_i32 {bound}, s18, {step}', f'v_cmp_le_i32_e32 vcc, {bound}, v0',
               's_xor_b64 s[28:29], vcc, -1', 's_and_b64 s[30:31], s[4:5], s[28:29]'):
        require(op in header, 'initial copy mask')
    for op in ('s_and_saveexec_b64 s[4:5], s[30:31]', 'v_add_u32_e32 v28, 0x100, v28',
               f'v_cmp_le_i32_e32 vcc, {bound}, v28'):
        require(op in stage, 'copy stride')
    ops = re.findall(r'^\s*((?:s_cbranch|s_waitcnt|global_load|flat_load|ds_write)\w*)\b', stage, re.M)
    stores = ['ds_write2_b32', 'ds_write_b32'] if packed else ['ds_write_b32']
    require(ops == ['s_cbranch_execz', 'global_load_dword', 's_waitcnt',
                    'global_load_dwordx3' if packed else 'global_load_dword',
                    's_waitcnt', *stores, 's_cbranch_execnz', 's_cbranch_vccz', 's_waitcnt'],
            'entry and copy loops')
    require(stage.count('s_waitcnt vmcnt(0)') == 2, 'load wait sites')


def table():
    iq.validate(iq.TABLE.read_text())
    base = next(csv.DictReader(iq.TABLE.read_text().splitlines()))
    trial = dict(base, arm='rows275', code_bytes='26880', instructions='4285', waits='363',
                 nops='8', lds_writes='19', sgpr='58',
                 sha256='7609a9713edcfd4861c47a5588dfc43acb76722daf790c9dda132b01d4c30150')
    rows = list(csv.DictReader(TABLE.read_text().splitlines()))
    require(rows == [base, trial], 'rows275 table')
    require(wave_loads() == [[3, 2, 2, 2], [1, 1, 1, 0]], 'copy geometry')
    return rows


def compare(tool, first, second):
    rows = iq.compare(tool, first, second, label='rows275', target_sgpr=(60, 58))
    for co, packed in ((first, False), (second, True)):
        check_asm(tool, co, packed)
    require([{k: str(v) for k, v in r.items()} for r in rows] == table(), 'compiled table differs')
    print('PASS  gfx906 gate and up, Q8_1 wave loads and waits')


def main(*, restore=restore, compare=compare, table=table, flag=FLAG, label='rows275'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    table()
    if not args.strata:
        require(not args.inputs and not args.sanitize, 'supply --strata to compile')
        print('PASS  Qwen4 packed activation copy table and wave coverage')
        return
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp / 'repo'
        work.mkdir()
        cc = Path(shutil.which(args.clang) or args.clang).resolve()
        env = iq.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        original, trial, apply = restore(work, args.strata.resolve(), env)
        replay(work, original, trial, args.sanitize, down=label == 'out277')
        if args.inputs:
            compare(*iq.compile_images(tmp, work, env, cc, args.inputs.resolve(), apply, flag, (label,)))


if __name__ == '__main__':
    main()
