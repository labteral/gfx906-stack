#!/usr/bin/env python3
"""Check Qwen 4 mode-8 IQ4_XS gate/up readers with CPU vectors or build HIP offline."""
from collections import Counter
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
from qwen4_slots291 import instructions, mixtures, walk_wave
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-iq299.patch'
TABLE = ROOT / 'docs/data/qwen4-iq299.csv'
WORK = TABLE.with_name('qwen4-iq299-work.csv')
MIX = TABLE.with_name('qwen4-iq299-groups.csv')
TRIAL = '157de9fa14d861e49ba7e1dcad0940485755bd4b'
FLAG = 'STRATA_TEST_IQ299'
GUARD = iq.GUARD + f' && ({FLAG} == 1 || {FLAG} == 2)'
ARMS = ('fold257', 'read299', 'iq299')


def restore(work, repo, env):
    _, before, install = iq.restore(work, repo, env)
    install()
    base, trial, apply = iq.overlay(work, env, PATCH, iq.TRIAL, TRIAL, GUARD, 2)
    require(before == base, 'expected fold257')
    install(True)
    install()
    return base, trial, apply


def extract(work, base, trial):
    hdr = work / 'engine/include/strata/quant/strata-quant-common.h'
    require(iq.staged.h.blob(hdr) == 'a81c652f967a21d34deca36de89cd80178382b30', 'quantization header')
    data = hdr.read_text()
    layout = between(data, '// block_iq4_xs:', 'static_assert(sizeof(block_iq4_xs)')
    table = between(data, 'GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)', 'GGML_TABLE_END()').split('\n', 1)[1]
    get = between(base, '__device__ __forceinline__ int get_int_b4(', '\n')
    decode = between(base, '__device__ __forceinline__ int2 get_int_from_table_16(', '#define ggml_cuda_dp4a')
    split = between(base, 'template<> struct Split<23> {', 'template<> inline constexpr bool kSplit<42>')
    ref = layout + 'alignas(4) constexpr int8_t kvalues_iq4nl[16] = {\n' + table + '};\n' + get + '\n' + decode + split
    new = between(trial, GUARD, '// SKIP_HOT / NV64_SUB16:')
    scope = between(trial, ' native_gu_fused_kernel(', '\n}\n')
    require(scope.count(GUARD) == 1 and scope.count('Reader::template load<kStageSplit>') == 2 and
            'TG == 23 && NT == 256 && !SKIP_HOT && !NV64_SUB16 && !SUB16_64, IQ299, Split<TG>>' in scope and
            scope.count('Split<TG>::apply(') == 4, 'reader scope')
    # Model the exact integer opcode on the host. The offline build also
    # checks the emitted device instructions, their count and the entire body digest.
    asm = 'asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(out) : "s"(0x04040404u), "v"(q), "v"(0x03020100u));'
    require(new.count(asm) == 1, 'unexpected mask operands')
    return ref, new.replace(asm, 'out = (0x04040404u & q) | 0x03020100u;')


def replay(work, base, trial, sanitize):
    ref, new = extract(work, base, trial)
    (work / 'ref299.inc').write_text(ref)
    opts = ['-std=c++17', '-O2', '-fno-strict-aliasing', '-ffp-contract=off', '-fno-fast-math', '-I', work]
    if sanitize:
        opts += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = work / 'replay'
    for old, change, expected in (('', '', 0), ('q >> 5', 'q >> 4', 2),
                                  ('0x04040404u & q', '0x00040404u & q', 2),
                                  ('q & 0x04040404u', 'q & 0x04040400u', 2),
                                  ('12 + iqs / 2', '11 + iqs / 2', 3),
                                  ('h[1] >> iqs', 'h[1] >> (iqs / 2)', 3),
                                  ('(unsigned short) h[0]', '(unsigned short) (h[0] ^ 1)', 3),
                                  ('4 * iqs', '3 * iqs', 4), ('vbq + kbx', 'vbq + 0', 3)):
        if old:
            require(new.count(old) == 1, 'missing mutation ' + old)
        (work / 'trial299.inc').write_text(new.replace(old, change))
        sp.run([os.environ.get('CXX', 'c++'), *opts, Path(__file__).with_suffix('.cpp').resolve(),
                '-o', exe], cwd=work, check=True)
        run = sp.run([exe], cwd=work, text=True, stdout=sp.PIPE)
        require(run.returncode == expected, f'wrong result for {old!r}, exit {run.returncode}')
        if not old:
            require(run.stdout == 'PASS  iq299 pairs=262144 headers=63488 segments=507904 partials=2031616\n',
                    'incomplete IQ4_XS replay')
            print(run.stdout, end='', flush=True)
    print('PASS  eight incorrect selector, scale and address variants rejected', flush=True)


def report(text, arm, length):
    """Trace a complete group with 64 work items per row and four passes per wave."""
    ops, jumps = instructions(text, length)
    # Index branches in program order. Sizes vary across arms, while branch
    # order is identical. The checked body digests also pin every condition.
    br = list(jumps)
    require(len(br) == 65 and ops.count('s_barrier') == 3, 'gate/up branch layout')
    if arm == 'iq299':
        require('s_mov_b32 s47, 0x4040404' in ops and 'v_mov_b32_e32 v25, 0x3020100' in ops and
                sum(bool(re.fullmatch(r'v_and_or_b32 v\d+, s47, v\d+, v25', op)) for op in ops) == 64,
                'fused selector operands')
    cn = 52 if arm == 'iq299' else 51
    for pos, condition in ((br[0]-1, 's_cmp_ge_i32 s7, s1'), (br[1]-1, 's_cmp_le_i32 s11, s10'),
                           (br[9]-1, f's_cmp_lg_u32 s{cn+1}, 4'), (br[10]-2, f's_cmp_lt_i32 s{cn}, 2'),
                           (br[15]-1, f's_cmp_gt_i32 s{cn}, 2'), (br[16]-2, f's_cmp_eq_u32 s{cn}, 3')):
        require(ops[pos] == condition, 'group or width dispatch')
    require(ops[br[62]-13].startswith('v_cmp_neq_f32_e32 vcc, 0, ') and
            jumps[br[62]] == br[62] + 23, 'zero maximum branch')

    def walk(n, wave, zero):
        # The 576 dwords per position require three trips for wave zero and
        # two for each of the others. Then four passes, two k iterations each.
        copy = ([True, True, False] if wave == 0 else [True, False]) * n
        choice = {0: False, 1: False, 3: True, 4: False, 5: iter(copy), 6: iter([True]*(n-1)+[False]),
                  7: False, 9: iter([False]*3+[True]), 10: n != 1, 11: True, 12: n == 4, 13: n != 1,
                  15: n == 2, 16: n == 4, 17: False, 19: False, 20: n > 2, 21: False, 23: False,
                  25: True, 26: False, 28: False, 30: False, 32: False, 34: True,
                  61: 2*wave >= n, 62: zero, 63: False}
        for branch in (18, 22, 27, 31):
            choice[branch] = iter([True, False]*4)
        counts = walk_wave(ops, jumps, {br[k]: value for k, value in choice.items()})
        active = int(2*wave < n)
        require(counts['s_barrier'] == 3 and counts['ds_write_b32'] == (2 + (wave == 0))*n and
                counts['global_load_dword'] == (3 + (wave == 0))*n and
                counts['global_store_dword'] == counts['global_store_byte'] == active and
                counts['ds_swizzle_b32'] == counts['v_mov_b32_dpp'] == 8*n and
                counts['v_add_f32_dpp'] == 24*n and counts['ds_write2_b32'] == 4*n,
                'staging, reduction or quantization path')
        return counts

    rows = []
    for n in range(1, 5):
        c, z = (sum((walk(n, w, zero) for w in range(4)), Counter()) for zero in (False, True))
        loads = {op: v for op, v in c.items() if op.startswith('flat_load')}
        extra = {'dword': 64, 'ubyte': 64} if arm == 'fold257' else {'dwordx2': 64}
        require(loads == {'flat_load_'+k: v for k, v in dict(extra, dwordx4=64).items()}, 'weight loads')
        rows.append(dict(arm=arm, positions=n, instructions=sum(c.values()), zero_max=sum(z.values()),
                         waits=c['s_waitcnt'], nops=c['s_nop'], weight_loads=sum(loads.values()),
                         lane_bytes=(16 + (5 if 'dword' in extra else 8))*64*64,
                         and_or=c['v_and_or_b32'], dots=c['v_dot4_i32_i8'], perm=c['v_perm_b32']))
    return rows


def recorded():
    original = iq.TABLE.read_text()
    iq.validate(original)
    row = list(csv.DictReader(original.splitlines()))[1]
    ref = {k: v if k in ('arm', 'sha256') else int(v) for k, v in row.items()}
    require(ref['sha256'] == 'c986e4b6f70c7e47df2f38d6e3f439a1578489f64e5f214d847d6124e7f445a8',
            'changed fold257 baseline')
    read = dict(ref, arm='read299', code_bytes=25608, instructions=3991, waits=282, nops=15,
                vector_loads=66, vgpr=80, sha256='ad666824ffa47e331c1b86e9135589b17f445df06f89ca2253d0cc1dafe8563c')
    fused = dict(read, arm='iq299', code_bytes=25120, instructions=3932, waits=284, nops=11,
                 vgpr=82, sha256='8a8aafdd4b4da75f343581866d031e52028aaae083a1ae6fbe3e502a1c4c1c6e')
    table, work = [ref, read, fused], []
    for arm, totals in zip(ARMS, ((8567, 10110, 11965, 13540), (8003, 9514, 11401, 13008),
                                  (7519, 9030, 10917, 12524))):
        base = arm == ARMS[0]
        for i, count in enumerate(totals):
            n = i + 1
            work.append(dict(arm=arm, positions=n, instructions=count, zero_max=count-22*((n+1)//2),
                             waits=((376, 549, 765, 970) if base else (312, 485, 733, 938))[i],
                             nops=((64, 32, 32, 0) if base else (64, 0, 0, 0))[i],
                             weight_loads=192 if base else 128, lane_bytes=(21 if base else 24)*4096,
                             and_or=608 if arm == 'iq299' else 96, dots=512*n, perm=1536))
    mix = [dict(arm=arm, **r) for i, arm in enumerate(ARMS[1:], 1) for r in mixtures(work[:4]+work[4*i:4*i+4])]
    for path, data in ((TABLE, table), (WORK, work), (MIX, mix)):
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return table, work


def compare(tool, first, second, third):
    table, work = [], []
    for co, label, regs in ((second, 'read299', 80), (third, 'iq299', 82)):
        ref, trial = iq.compare(tool, first, co, baseline='fold257', label=label, target_vgpr=(79, regs))
        if not table:
            table.append(ref)
        require(table[0] == ref, 'different fold257 baseline')
        table.append(trial)
    for row, co in zip(table, (first, second, third)):
        text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+iq.TARGET, co)
        work.extend(report(text, row['arm'], row['instructions']))
    return table, work


def rebuild(tmp, work, env, cc, inputs, apply):
    images = iq.compile_images(tmp, work, env, cc, inputs, apply, FLAG, ARMS[1:], common=('-D'+iq.FLAG+'=1',))
    require(compare(*images) == recorded(), 'IQ4_XS kernel or branch counts changed')
    print('PASS  both IQ4_XS readers, one to four positions, zero and nonzero maxima')


if __name__ == '__main__':
    iq.cli(__doc__, recorded, restore, replay, rebuild)
