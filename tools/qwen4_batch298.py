#!/usr/bin/env python3
"""Check Qwen 4 Q4_K down blocks with one to four positions at the same expert."""
import csv
import os
from pathlib import Path
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_slots291 as slots
from qwen4_offline import ROOT, between, require

iq = slots.iq
PATCH = ROOT / 'tools/qwen4-batch298.patch'
TABLE = ROOT / 'docs/data/qwen4-batch298.csv'
WORK = TABLE.with_name('qwen4-batch298-work.csv')
MIX = TABLE.with_name('qwen4-batch298-groups.csv')
TRIAL = 'd1c9c2ce20012420eac8437253c3da657bee3baa'
FLAG = 'STRATA_TEST_BATCH298'
GUARD = slots.GUARD + ' && ' + FLAG + ' == 1'


def restore(work, repo, env):
    _, before, install = slots.restore(work, repo, env)
    install()
    base, trial, apply = iq.overlay(work, env, PATCH, slots.TRIAL, TRIAL, GUARD, 3)
    require(before == base, 'expected slots291')
    return base, trial, apply


def extract(base, trial):
    read, single = slots.extract(base, base)
    helper, bounds, branch = [piece.split('#endif', 1)[0] for piece in trial.split(GUARD)[1:]]
    require('NT == 256 && !SKIP_HOT && !NV16_SUB8 && !HALO_SUB512) ? 4 : 1)' in bounds, 'wave cap')
    kernel = between(base, ' native_down_lds_kernel(', '\n}\n')
    original = between(kernel, slots.GUARD, '#endif')
    prefix, end = original.rsplit('    }', 1)
    require(original.endswith('    }\n') and prefix + GUARD + branch + '#endif\n    }' + end in trial,
            'batch path outside the regular Q4_K specialization')
    # Advance the actual block copy, reduction inputs and destination writes
    # in separate phases. The fixture emulates the barrier and all four waves.
    copy = between(helper, 'if (tid < 48 * N)', '__syncthreads();') + '__syncthreads();'
    require(helper.count('fold278(s0, s1);') == helper.count('__syncthreads();') == 1,
            'unexpected barrier or reduction')
    helper = helper.replace('template<int N> __device__ __forceinline__ void batch298(',
                            'template<int Phase, int N> static void batch298(bool& entered, ')
    helper = helper.replace(copy, 'entered = true;\n    if constexpr (Phase == 0) {\n        ' +
                            copy.split('__syncthreads')[0] + '    return;\n    }')
    helper = helper.replace('fold278(s0, s1);', '''auto& values = sums[tid/64][p];
        for (int j = 0; j < N; ++j) {
            if constexpr (Phase == 1) {
                values[0][j].x[tid%64] = s0[j];
                values[1][j].x[tid%64] = s1[j];
            } else {
                s0[j] = values[0][j].x[tid%64];
                s1[j] = values[1][j].x[tid%64];
            }
        }
        if constexpr (Phase == 1) continue;''')
    for n in (2, 3, 4):
        call = f'batch298<{n}>(tid,'
        require(branch.count(call) == 1, 'batch dispatch')
        branch = branch.replace(call, f'batch298<Phase, {n}>(entered, tid,')
    require(single.endswith('    }\n'), 'single position scope')
    return read, helper, single[:-6] + branch + '    }\n'


def replay(work, base, trial, sanitize):
    read, helper, body = extract(base, trial)
    opts = ['-std=c++17', '-O2', '-ffp-contract=off', '-fno-fast-math',
            '-fno-strict-aliasing', '-DTEST_BATCH298', '-I', work]
    if sanitize:
        opts += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    source = Path(slots.__file__).with_suffix('.cpp').resolve()
    exe = work / 'replay'
    for old, new, expected in (('', '', 0), ('48 * N', '48 * N - 1', 3),
                               ('e1 - e0 <= 4', 'e1 - e0 <= 5', 3),
                               ('e1 - e0 >= 2', 'e1 - e0 >= 3', 3),
                               ('sh_raw + kbx * 8;\n    const uint8_t* w', 'sh_raw + kbx * 0;\n    const uint8_t* w', 4),
                               ('xk + j * 16', 'xk + j * 8', 4),
                               ('0x104', '0x103', 5), ('ent_dst[e0 + j]', 'ent_dst[e0]', 6),
                               ('dst[r0 + 8]', 'dst[r0 + 7]', 6)):
        if old:
            require((read + helper + body).count(old) == (2 if old == 'xk + j * 16' else 1),
                    'missing mutation ' + old)
        for file, text in (('read291.inc', read), ('batch298.inc', helper), ('slots291.inc', body)):
            (work / file).write_text(text.replace(old, new))
        sp.run([os.environ.get('CXX', 'c++'), *opts, source, '-o', exe], cwd=work, check=True)
        result = sp.run([exe], cwd=work, text=True, stdout=sp.PIPE)
        require(result.returncode == expected, f'wrong result for {old!r}, exit {result.returncode}')
        if not old:
            require(result.stdout == 'PASS  batch298 headers=23265280 partials=23101440 stores=721920 '
                    'guards=2693586 copies=4512 fallbacks=72288\n', 'incomplete batch replay')
            print(result.stdout, end='', flush=True)
    print('PASS  eight incorrect copy, dispatch, input, reduction and output variants rejected', flush=True)


def report(text):
    """Walk full 64-row tiles, for valid groups with exactly one to four positions."""
    ops, jumps = slots.instructions(text, 3950)
    for i, op in ((4, 's_cmp_ge_i32 s7, s1'), (14, 's_cmp_le_i32 s13, s12'),
                  (24, 's_cmp_eq_u32 s30, 1'), (28, 's_cmp_eq_u64 s[18:19], 0x200'),
                  (31, 's_cmp_eq_u64 s[20:21], 0x120'), (46, 'v_cmp_le_i64_e32 vcc, s[26:27], v[1:2]'),
                  (50, 'v_cmp_gt_u32_e32 vcc, 48, v0'), (272, 's_cmp_lt_i32 s30, 2'),
                  (276, 's_cmp_lt_u32 s30, 5'), (289, 'v_cmp_le_i64_e32 vcc, s[8:9], v[1:2]'),
                  (294, 's_cmp_lt_i32 s30, 3'), (296, 's_cmp_lg_u32 s30, 3'),
                  (298, 's_movk_i32 s0, 0xc0'), (3267, 's_movk_i32 s0, 0x90'),
                  (3652, 's_movk_i32 s7, 0x60')):
        require(ops[i] == op, 'batch dispatch drift at ' + str(i))
    require([i for i, op in enumerate(ops) if op == 's_barrier'] == [69, 319, 829, 861, 3288, 3673],
            'barrier location')
    for test, back, start in ((148, 267, 143), (3774, 3948, 3769), (3413, 3646, 3408), (467, 759, 462)):
        require(jumps[back] == start and ops[test-2].startswith('s_cmpk_eq_i32 ') and
                ops[test-2].endswith('0x4800'), 'row pair loop changed')

    def walk(n, wave):
        # The group shares one copy. Wave w participates if 64*w < 48*n.
        # Lane zero in both wave halves writes a pair on each of four passes.
        skip = 64*wave >= 48*n
        end = iter((False, False, False, True))
        choice = {5: False, 15: False, 39: n != 1, 47: False, 52: skip, 148: end, 257: False, 271: n == 1,
                  275: False, 282: False, 290: False, 295: n == 2, 297: n == 3,
                  301: skip, 467: end, 728: False, 3266: n == 4, 3270: skip, 3413: end, 3622: False,
                  3651: n > 2, 3655: skip, 3774: end, 3931: False}
        c = slots.follow(ops, jumps, choice, n)
        # With three entries, each wave also reads three destination IDs together.
        require(c['s_barrier'] == 1 and c['v_dot4_i32_i8'] == 36*n and c['v_perm_b32'] == 16 and
                c['global_load_dwordx3'] == int(not skip) + (n == 3) and c['ds_write2_b32'] == int(not skip) and
                c['ds_write_b32'] == int(not skip), 'copy or activation work changed')
        return c
    return slots.block_counts('batch298', walk)


def compare(tool, first, second):
    table = iq.compare(tool, first, second, baseline='slots291', label='batch298', target=slots.TARGET,
                       target_vgpr=(61, 64), offsets=(139, 43))
    results = []
    for trial, co in enumerate((first, second)):
        text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+slots.TARGET, co)
        results.extend(report(text) if trial else slots.report(text, True))
    return table, results


def recorded():
    prior, counts = slots.recorded()
    trial = dict(prior[1], arm='batch298', code_bytes=23440, instructions=3950, waits=196, nops=27,
                 swizzle=40, dpp_add=120, dpp_move=40, dots=320, perm=16, vector_loads=125,
                 lds_reads=90, lds_writes=9, barriers=6, vgpr=64,
                 sha256='2b8a8f17ebb11dd21f38b6c50894612318880f82b2898199edddb1036bc2aa38')
    table, work = [prior[1], trial], counts[4:]
    for i, n in enumerate(range(1, 5)):
        copies = (48*n+63)//64
        work.append(dict(arm='batch298', positions=n, outputs=64*n, instructions=(2559, 3610, 4681, 5729)[i],
                         waits=(85, 130, 167, 227)[i], nops=(80, 16, 16, 0)[i], barriers=4, dots=144*n,
                         perm=64, vector_loads=96+copies+4*(n > 1), lds_reads=12*n, lds_writes=2*copies,
                         swizzle=32*n, stores=32*n))
    both = TABLE.with_name('qwen4-batch298-fold.csv')
    for path, data in ((TABLE, table), (WORK, work), (MIX, slots.mixtures(work)),
                       (both, slots.mixtures(counts[:4] + work[4:]))):
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return table, work


def rebuild(tmp, work, env, cc, inputs, apply):
    common = ('-D'+slots.fold.FLAG+'=1', '-D'+slots.FLAG+'=1')
    result = compare(*iq.compile_images(tmp, work, env, cc, inputs, apply, FLAG, ('batch298',), common=common))
    require(result == recorded(), 'Q4_K batch kernel or branch counts changed')
    print('PASS  one to four positions at the same expert, four waves per block')


if __name__ == '__main__':
    iq.cli(__doc__, recorded, restore, replay, rebuild)
