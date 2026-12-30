#!/usr/bin/env python3
"""Check Qwen 4 mode-8 IQ2_XXS signed table lookups on the CPU or build HIP offline."""
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
from qwen4_slots291 import instructions, walk_wave
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-sign305.patch'
TABLE = ROOT / 'docs/data/qwen4-sign305.csv'
WORK = TABLE.with_name('qwen4-sign305-work.csv')
TARGET = iq.TARGET.replace('ILi23E', 'ILi16E')
TRIAL = '1555bfba27dd9c73702b17f378f5543eba1596cf'
FLAG = 'STRATA_TEST_SIGN305'
GUARD = iq.GUARD.replace(iq.FLAG, FLAG)
ARMS = ('base', 'sign305')


def restore(work, repo, env):
    return iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD, occurrences=7)


def extract(work, base, trial):
    hdr = work / 'engine/include/strata/quant/strata-quant-common.h'
    require(iq.staged.h.blob(hdr) == 'a81c652f967a21d34deca36de89cd80178382b30', 'quantization header')
    data = hdr.read_text()
    layout = between(data, '// block_iq2_xxs:', 'static_assert(sizeof(block_iq2_xxs)')
    table = between(data, 'GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)', 'GGML_TABLE_END()').split('\n', 1)[1]
    get = between(base, '__device__ __forceinline__ int get_int_b2(', '__device__ __forceinline__ uint32_t unpack_ksigns')
    fmt = between(base, 'template<int TY> struct Fmt;', '    __device__ static float dot(')
    split = between(base, '__device__ __forceinline__ int iq2_swar_neg', '// IQ2_XS and IQ2_S share')
    ref = layout + 'constexpr uint64_t iq2xxs_grid[256] = {\n' + table + '};\n' + get + fmt + '};\n' + split
    new = between(trial, 'struct Sign305 : Split<16>', '#endif')
    sub = between(trial, GUARD, '\n}\n')
    # Both helper instantiations stop at the input to the common shuffle tree.
    require('void row_dot2_80_sub16(' in sub and sub.count('S::template load<STAGE_GRID>') == 4,
            'unexpected 80-item reader')
    sub = sub[:sub.index('#pragma unroll\n            for (int o = 8;')] + '        }\n    }\n}\n'
    scope = between(trial, ' native_gu_fused_kernel(', '\n}\n')
    require('case 16: STRATA_GU_FUSED_PDL(16)' in base and scope.count(GUARD) == 4 and
            'TG == 16 && NT == 256 && !SKIP_HOT && !NV64_SUB16 && !SUB16_64;' in scope and
            'sgrid[use305 ? 384 : kGridN]' in scope and 'if constexpr (use305) Sign305::stage(sgrid, tid)' in scope and
            'GridReader = std::conditional_t<use305, Sign305, Split<TG>>;' in scope and
            'row_dot2_80_sub16<TG, NTC, true, kStageSplit, 80, GridReader>' in scope and
            scope.count('GridReader::template load<kStageSplit>') == 2, 'IQ2_XXS reader scope')
    return ref, new + sub


def replay(work, base, trial, sanitize):
    ref, new = extract(work, base, trial)
    (work / 'ref305.inc').write_text(ref)
    opts = ['-std=c++17', '-O2', '-fno-strict-aliasing', '-ffp-contract=off', '-fno-fast-math', '-I', work]
    if sanitize:
        opts += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = work / 'replay'
    for old, change, expected in (('', '', 0), ('0x00d5e7f8u', '0x00d5e7f9u', 2),
                                  ('__popc(tid) & 1u', '__popc(tid) & 0u', 2),
                                  ('0x00810204u', '0x00810200u', 2),
                                  ('0x30303030u', '0x30303000u', 2),
                                  ('7 * j', '6 * j', 2), ('aux >> 27', 'aux >> 28', 3),
                                  ('vbq + kbx', 'vbq + 0', 3),
                                  ('2 * iqs', 'iqs', 3), ('using S = Reader305;', 'using S = Sign305;', 6)):
        if old:
            require(new.count(old) == 1, 'missing mutation ' + old)
        (work / 'trial305.inc').write_text(new.replace(old, change))
        sp.run([os.environ.get('CXX', 'c++'), *opts, Path(__file__).with_suffix('.cpp').resolve(),
                '-o', exe], cwd=work, check=True)
        run = sp.run([exe], cwd=work, text=True, stdout=sp.PIPE)
        require(run.returncode == expected, f'wrong result for {old!r}, exit {run.returncode}')
        if not old:
            require(run.stdout == 'PASS  sign305 pairs=32768 headers=63488 segments=507904 partials=2031616\n',
                    'incomplete IQ2_XXS replay')
            print(run.stdout, end='', flush=True)
    print('PASS  nine reader mutations detected')


def report(text, arm, length):
    """Trace one full block, 2,048 inputs, 32 gate/up pairs, one to four positions."""
    ops, jumps = instructions(text, length)
    br = list(jumps)
    folded = arm in ('fold307', 'both307')
    new = arm in ('sign305', 'both307')
    require((folded or arm in ARMS) and len(br) == (66 if folded else 70) and ops.count('s_barrier') == 3,
            'gate/up branches')
    dispatch = 16 if folded else 12
    maximum = br[63 if folded else 67]
    width, passes = (50, 51) if new else (52, 38)
    for pos, condition in ((br[0]-1, 's_cmp_ge_i32 s7, s0'), (br[1]-1, 's_cmp_le_i32 s11, s10'),
                           (br[4]-1, 's_cmp_lt_i32 s10, s11'), (br[10]-1, f's_cmp_lg_u32 s{passes}, 4'),
                           (br[11]-2, f's_cmp_lt_i32 s{width}, 2'), (br[dispatch]-1, f's_cmp_gt_i32 s{width}, 2'),
                           (br[dispatch+1]-2, f's_cmp_eq_u32 s{width}, 3')):
        require(ops[pos] == condition, 'group or width dispatch')
    require(('s_movk_i32 s20, 0x7f' if new else 's_movk_i32 s7, 0xff') in ops[:br[2]] and
            ops[maximum-13].startswith('v_cmp_neq_f32_e32 vcc, 0, ') and jumps[maximum] == maximum+23,
            'staging or zero maximum branch')

    def walk(n, wave, zero):
        # The upper two waves skip the sign table. All four waves stage
        # activations and run four row passes with two k steps per pass.
        copy = ([True, True, False] if wave == 0 else [True, False]) * n
        choice = {0: False, 1: False, 2: new and wave >= 2, 4: True, 5: False, 6: iter(copy),
                  7: iter([True]*(n-1)+[False]), 8: False, 10: iter([False]*3+[True])}
        # LLVM lays out the four width cases differently with the single-writer fold.
        if folded:
            choice.update({11: n != 1, 12: True, 13: n == 4, 14: n != 1, 16: n == 2, 17: n == 4,
                           18: False, 20: False, 21: n > 2, 22: False, 24: False, 26: True, 27: False,
                           29: False, 31: False, 33: False, 35: True, 62: 2*wave >= n, 63: zero, 64: False})
            loops = (19, 23, 28, 32)
        else:
            choice.update({11: n == 1, 12: n == 2, 13: n == 4, 14: False, 16: False, 17: False,
                           19: True, 21: n != 2, 22: False, 24: False, 26: n == 4, 27: n == 1,
                           28: False, 30: False, 32: False, 33: False, 34: False, 36: False,
                           38: False, 40: True, 66: 2*wave >= n, 67: zero, 68: False})
            loops = (15, 23, 31, 37)
        for branch in loops:
            choice[branch] = iter([True, False]*4)
        counts = walk_wave(ops, jumps, {br[k]: value for k, value in choice.items()}, limit=4608)
        active = int(2*wave < n)
        require(counts['s_barrier'] == 3 and counts['ds_write2_b32'] == 4*n and
                counts['global_load_dwordx2'] == 1 and counts['global_load_dword'] == (3+(wave == 0))*n and
                counts['ds_write_b32'] == (2+(wave == 0))*n + (1+(wave < 2) if new else 0) and
                counts['global_store_dword'] == counts['global_store_byte'] == active and
                counts['ds_bpermute_b32'] == (0 if folded else 40*n) + 10*active and
                counts['ds_swizzle_b32'] == counts['v_mov_b32_dpp'] == (8*n if folded else 0) and
                counts['v_add_f32_dpp'] == (24*n if folded else 0) and counts['v_dot4_i32_i8'] == 128*n,
                'staging, reduction or output changed')
        return counts

    rows = []
    for n in range(1, 5):
        c, z = (sum((walk(n, w, zero) for w in range(4)), Counter()) for zero in (False, True))
        loads = {op: v for op, v in c.items() if op.startswith('flat_load')}
        extra = {'flat_load_dwordx2': 64} if new else {'flat_load_dword': 128}
        require(loads == dict(extra, flat_load_ushort=64) and
                c['ds_read2st64_b32'] == (0 if new else 256) and
                c['ds_read_b32'] == 32*n + (512 if new else 0), 'weight and grid reads')
        rows.append(dict(arm=arm, positions=n, instructions=sum(c.values()), zero_max=sum(z.values()),
                         waits=c['s_waitcnt'], nops=c['s_nop'], weight_loads=sum(loads.values()),
                         lane_bytes=10*64*64, grid_reads=c['ds_read2st64_b32']+c['ds_read_b32']-32*n,
                         dots=c['v_dot4_i32_i8'], perm=c['v_perm_b32']))
    return rows


def compare(tool, first, second):
    table = iq.compare(tool, first, second, target=TARGET, label=ARMS[1], offsets=(507, 156),
                       target_sgpr=(60, 58), target_lds=(3072, 2560))
    work = []
    for row, co in zip(table, (first, second)):
        text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+TARGET, co)
        work.extend(report(text, row['arm'], row['instructions']))
    return table, work


def recorded():
    ref = dict(arm='base', code_bytes=28644, instructions=4584, waits=344, nops=0, bpermute=190, swizzle=0,
               dpp_add=0, dpp_move=0, dots=480, perm=0, vector_loads=75, lds_reads=247, lds_writes=19,
               barriers=3, vgpr=82, sgpr=60, fixed_lds=3072, private_bytes=0, spills=0,
               sha256='24a137fcef18839acc19a392d66013c81e1e82ef9b4e0f94784bc58296c663a9')
    trial = dict(ref, arm='sign305', code_bytes=23796, instructions=3982, waits=338, nops=10, perm=192,
                 vector_loads=51, lds_reads=343, lds_writes=20, sgpr=58, fixed_lds=2560,
                 sha256='6fde62767b28a7fd23444932506fcc83673c3595ba11d7ee398bfd21d11235ae')
    table, work = [ref, trial], []
    for arm, totals, waits in (('base', (9287, 11742, 14029, 16068), (380, 905, 1169, 1422)),
                               ('sign305', (7791, 9926, 12117, 14556), (508, 649, 817, 1486))):
        new = arm == 'sign305'
        for i, count in enumerate(totals):
            n = i+1
            work.append(dict(arm=arm, positions=n, instructions=count, zero_max=count-22*((n+1)//2),
                             waits=waits[i], nops=(0, 64, 64, 32)[i] if new else 0,
                             weight_loads=128 if new else 192, lane_bytes=40960,
                             grid_reads=512 if new else 256, dots=512*n, perm=512 if new else 0))
    for path, data in ((TABLE, table), (WORK, work)):
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return table, work


def rebuild(tmp, work, env, cc, inputs, apply):
    images = iq.compile_images(tmp, work, env, cc, inputs, apply, FLAG, ARMS[1:])
    require(compare(*images) == recorded(), 'IQ2_XXS kernel or branch counts changed')
    print('PASS  IQ2_XXS signed table, one to four positions, zero and nonzero maxima')


if __name__ == '__main__':
    iq.cli(__doc__, recorded, restore, replay, rebuild)
