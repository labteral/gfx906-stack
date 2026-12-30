#!/usr/bin/env python3
"""Check lane-zero reductions and destination writes in Qwen 4 Q4_K down kernels."""
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
import qwen4_out277 as down
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-fold278.patch'
TABLE = ROOT / 'docs/data/qwen4-fold278.csv'
TRIAL = 'b8cf5767b7333e270e421c0027d9b6a21454b027'
FLAG = 'STRATA_TEST_FOLD278'
GUARD = iq.GUARD.replace(iq.FLAG, FLAG)


def restore(work, repo, env):
    base, trial, apply = iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD)
    require('else STRATA_DOWN_LDS_PDL(12);' in base and 'const int tid = threadIdx.x, lane = tid & 31' in
            between(base, ' native_down_lds_kernel(', '\n}\n'), 'down dispatch')
    return base, trial, apply


def replay(work, base, trial, sanitize):
    reference = between(base, '__device__ __forceinline__ float warp_sum(float v)', '\n}\n') + '\n}\n'
    helper = between(trial, GUARD, '#endif').split('\n', 1)[1]
    code = (reference + helper).replace('__device__ __forceinline__ ', '').replace('float ', 'Wave ')

    def writer(text, name):
        # Keep the actual output code. Multiplying a Wave by sd selects
        # the simulated lane, including the writer at hardware lane 32.
        kernel = between(text, ' native_down_lds_kernel(', '\n}\n')
        loop = between(kernel, 'for (int p = 0; p < LDS_RB / (2 * kWarps);', '\n            };')
        body = loop.split('\n                }\n', 1)[1]
        require('out[(size_t) ent_dst[c0 + j]' in body and ('fold278(s0, s1);' in body) == (name == 'candidate'),
                'output extraction')
        return f'''
template<int NTC>
void {name}(const Wave (&a)[NTC], const Wave (&b)[NTC], float *out, Layout L, const int *ent_dst,
            int c0, int r0, int r1, bool two, int lane) {{
    constexpr int TD = 12, NT = 256;
    constexpr bool SKIP_HOT = false, NV16_SUB8 = false, HALO_SUB512 = false;
    constexpr float sd = 1.0f;
    Wave s0[NTC], s1[NTC];
    std::copy_n(a, NTC, s0);
    std::copy_n(b, NTC, s1);
{body}
}}
'''
    code += writer(base, 'original')
    code += f'#define STRATA_HIP_GFX906 1\n#define __gfx906__ 1\n#define {FLAG} 1\n'
    output = writer(trial, 'candidate')
    source = Path(__file__).with_suffix('.cpp').resolve()
    opt = ['-std=c++17', '-O2', '-ffp-contract=off', '-fno-fast-math', '-I', work]
    if sanitize:
        opt += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    correct = code+output
    for text, expected in ((correct, 0), (correct.replace('0x104', '0x103'), 2),
                           (code+output.replace('if (two)', 'if (true)', 1), 3),
                           (code+output.replace('ent_dst[c0 + j]', 'ent_dst[c0]', 1), 3)):
        require((correct == text) == (expected == 0), 'missing mutation')
        (work / 'fold278.inc').write_text(text)
        exe = work / 'replay'
        sp.run([os.environ.get('CXX', 'c++'), *opt, source, '-o', exe], cwd=work, check=True)
        require(sp.run([exe], cwd=work).returncode == expected, 'down projection replay')
    print('PASS  wrong shift, missing tail guard and stale destination rejected', flush=True)


def verify_destinations(body):
    # Clang duplicates four destination loads when it separates a partial
    # row pair from a full one. Check the disjoint masks and both skip edges.
    code = [(op.strip(), int(addr, 16)) for op, addr in
            re.findall(r'^\s*([a-z]\w+[^\n]*?)// ([\dA-Fa-f]+):', body, re.M)]
    ops = [op for op, _ in code]
    pc = {addr: i for i, (_, addr) in enumerate(code)}
    for inst in ('v_add_u32_e32 v10, 8, v4', 'v_cmp_le_i32_e64 s[10:11], s16, v10'):
        require(inst in ops, 'missing second row bound')

    def skip(i, words):
        require(ops[i] == f's_cbranch_execz {words}', 'expected empty-mask branch')
        return pc[code[i][1]+4*(words+1)]

    def arm(start, end, stores):
        part = ops[start:end]
        loads = [op for op in part if op.startswith('global_load_dword ')]
        require(len(loads) == 1 and sum(op.startswith('global_store_dword ') for op in part) == stores,
                'destination access')
        require(not any(op.startswith(('s_branch','s_cbranch')) or 'exec' in op for op in part),
                'nonlinear store arm')
        return loads[0].split(', ', 1)[1]

    reads = []
    for i, op in enumerate(ops):
        if op != 's_cbranch_execz 23':
            continue
        mask = ops[i-2].split()[1].rstrip(',')
        other = ops[i-1].split()[1].rstrip(',')
        flip = skip(i, 23)
        end = skip(flip+1, 29)
        require(ops[i-2] == f's_and_saveexec_b64 {mask}, s[10:11]' and
                ops[i-1] == f's_xor_b64 {other}, exec, {mask}' and
                ops[flip] == f's_andn2_saveexec_b64 {other}, {other}' and
                ops[end].startswith('s_or_b64 exec, exec,'), 'paired store masks')
        dest = arm(i+1, flip, 1)
        require(dest == arm(flip+2, end, 3), 'different destination pointers')
        reads.append(dest)
    require(reads == ['v20, s[36:37]']*3+['v20, s[40:41]'], 'missing duplicate load sites')


def table():
    base = down.table()[0]
    trial = dict(base, arm='fold278', code_bytes=14852, instructions=2527, waits=133, nops=20, bpermute=40,
                 swizzle=20, dpp_add=60, dpp_move=20, vector_loads=94,
                 sha256='58aed7653aa9e950ea3d961bb4c73cdb88acac686ceeef8e47be5b4e19ab377f')
    require(list(csv.DictReader(TABLE.read_text().splitlines())) ==
            [{k: str(v) for k, v in r.items()} for r in (base, trial)], 'down fold table')
    return [base, trial]


def compare(tool, first, second):
    rows = iq.compare(tool, first, second, label='fold278', target=down.TARGET, offsets=(139, 43))
    require(rows == table(), 'compiled reduction differs')
    verify_destinations(tool('llvm-objdump', '-d', '--no-show-raw-insn',
                             '--disassemble-symbols='+down.TARGET, second))
    print('PASS  Q4_K down reductions and four pairs of alternative destination loads')


def rebuild(tmp, work, env, cc, inputs, apply):
    compare(*iq.compile_images(tmp, work, env, cc, inputs, apply, FLAG, ('fold278',)))


if __name__ == '__main__':
    iq.cli(__doc__, table, restore, replay, rebuild)
