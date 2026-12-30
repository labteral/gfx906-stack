#!/usr/bin/env python3
"""Verify the optional three-row Qwen 4 projection with two distinct reduction trees."""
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
from qwen4_fc210 import between, check, fn, q, sub
from qwen4_wave212 import overlay

PATCH = fc.ROOT / 'qwen4-mixed216.patch'
DATA = fc.ROOT.parent / 'docs/data/qwen4-mixed216.csv'
FILES = (fc.NH, fc.MTP, fc.NARROW, fc.MM)
FLAG = 'STRATA_GFX906_FC216'


def stage(tmp, work, git, cc):
    env = q.staged.environment(tmp, cc)
    env['GIT_CEILING_DIRECTORIES'] = str(tmp)
    with scoped.dict(q.head.BLOBS, {fc.GEN: fc.GEN_OID}):
        q.head.restore(git.resolve(), work, env)
    original, before, _ = fc.stage(work, env)
    before[fc.NARROW] = original[fc.NARROW]
    new, apply = overlay(work, env, before, PATCH, FILES)
    return env, original, new, apply


def table():
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))
    check([r['case'] for r in rows] == ['wave', 'narrow', 'mixed'], 'expected wave + narrow vs mixed')
    for row, cols in zip(rows, (8, 4, 12)):
        check(int(row['columns']) == cols and int(row['logical_weight_bytes']) == 2048*64*34 and
              int(row['launches_including_quantizer']) == 2, 'projection or weight count')
        check(re.fullmatch('[a-f0-9]{64}', row['isa_sha256']), 'ISA hash')
    check([int(r['vgpr']) for r in rows] == [63, 102, 112] and
          rows[0]['isa_sha256'] == fc.RESOURCES[8][-1], 'wave or resource change')
    check(12*64*36 == 27648 < 8*128*36, 'scratch size')
    return rows


def verify(tool, control, trial, narrow):
    from maya_ack177 import fetch_records
    base, new, tail = (fetch_records(tool, co) for co in (control, trial, narrow))
    added, = set(new) - set(base)
    check('fc216_kernel' in added and len(base) == 2152 and len(tail) == 33 and
          all(v == new.get(k) for k, v in base.items()), 'kernel coverage or drift')
    first, = [k for k in base if 'native_mmvq_wave_kernel' in k and 'Q80BlockELi8EEELi8ELi2ELi2' in k]
    last, = [k for k in tail if 'Q80ELi4ELi1ELi4ELi2ELi2' in k]
    # Check static instruction sites per kernel. Loop trips and lane ownership differ.
    ops = ('v_dot4_i32_i8', 'op_sel_hi:[1,0,0]', 'op_sel_hi:[0,1,0]', 'v_cvt_f32_f16',
           'v_fmac_f32', 'v_mul_f32', 'ds_swizzle_b32', 'ds_bpermute_b32', 'v_add_f32', 's_barrier')
    cases = [(control, first, base[first], [32, 16, 0, 8, 16, 0, 0, 96, 96, 0]),
             (narrow, last, tail[last], [128, 0, 16, 4, 0, 16, 16, 1, 17, 0]),
             (trial, added, new[added], [96, 8, 4, 12, 32, 4, 52, 0, 58, 0])]
    for row, (co, key, info, counts) in zip(table(), cases):
        check(info['sha256'] == row['isa_sha256'], 'instruction drift')
        check(not any(info[k] for k in ('group_segment_fixed_size', 'private_segment_fixed_size',
                                         'vgpr_spill_count', 'sgpr_spill_count')), 'spills or scratch')
        assembly = tool('llvm-objdump', '-d', '--disassemble-symbols=' + key, co)
        check([assembly.count(op) for op in ops] == counts, 'dot, scale, accumulation or reduction drift')
        check([info['text_bytes'], info['vgpr_count'], info['sgpr_count'],
               assembly.count('vmcnt'), assembly.count('lgkmcnt')] ==
              [int(row[k]) for k in ('code_bytes', 'vgpr', 'sgpr', 'vm_waits', 'lgkm_waits')], 'static counters')
    print('PASS  four FC210 objects reproduced when disabled, 2152 unchanged native kernels and one addition')


def narrow(work, env):
    """Expand the existing 4x4 fold and its last two shuffles inside a CPU coroutine."""
    root = work / 'engine' / fc.CUDA
    header = root / 'gfx906_narrow_dense.cuh'
    hc = (root / 'gfx906_narrow_hc.cuh').read_text()
    check(fc.blob(hc.encode()) == '997af577c42f4de80579fe7e5438c78a49b0b994', 'narrow fold drift')
    # Avoid undefined behavior on the CPU for vector loads at 2- and 4-byte alignment.
    raw = header.read_bytes()
    check(fc.blob(raw) == '3be2f00e22469b06b6a78b904bc2751f50f1048e', 'narrow baseline')
    patch = (fc.ROOT / 'qwen4_alignment.patch').read_bytes()
    for opts in ([], ['-R']):
        sp.run(['git', 'apply', '--no-index', *opts, '-'], cwd=work, env=env, input=patch, check=True)
        if not opts:
            d = header.read_text()
    check(header.read_bytes() == raw and fc.blob(d.encode()) == '9c9943d6ecc9ec41aeb80e7d2f29db9bb70bfbf7',
          'aligned host loaders or reversal')
    head = (between(d, '__device__ __forceinline__ float h2f(', '// every format:') +
            between(d, 'struct Q80 {', '__device__ __forceinline__ int dot4('))
    fold = fn(hc, 'template <int M, int BIT> __device__ __forceinline__ void fold(')
    fold = fold[fold.index('    const bool up'):fold.rindex('}')]
    fold = sub(fold, 'xperm<BIT>(send)', '(co_await shuffle(send, BIT, 64))')
    reduction = fn(d, 'template <int V, int BIT> __device__ __forceinline__ float reduce(')
    check('fold<V / 2, BIT>(q); idx += (__lane_id() & BIT) ? V / 2 : 0;' in reduction and
          'q[0] += xperm<BIT>(q[0]);' in reduction, 'narrow tree')
    body = fn(d, 'template <class D, int TP, int WK, int PR, int DP, int LB>')
    body = sub(body, '__global__ void kernel', 'Lane kernel')
    body = sub(body, '__shared__ float part', 'float part')
    body = sub(body, 'D::load(w +', 'count_full(weights_begin + row * 64 + u); D::load(w +')
    steps = ['static_assert(V == 16 && WK == 1 && TP == 4 && PR == 4);']
    for bit in (1, 2, 4, 8):
        steps.append(f'{{ constexpr int M = {8//bit}, BIT = {bit}; float* v = q;\n' +
                     fold + 'idx += (__lane_id() & BIT) ? M : 0; }')
    for bit in (16, 32):
        steps.append(f'q[0] += co_await shuffle(q[0], {bit}, 64);')
    body = sub(body, 'const float s = reduce<V, 1>(q, idx);', '\n'.join(steps) + '\nconst float s = q[0];')
    (work / 'narrow216.inc').write_text(head + body + '\n')


def extract(work, env, original, new, halves=False):
    fc.extract(work, original, new)
    narrow(work, env)
    n, m = new[fc.NARROW], new[fc.MM]
    routes = work / 'routes.inc'
    check('case 8: GO(nd::Q80, 4, 2, 2, 120);' in n, 'Q8_0 narrow launch')
    sig = 'bool gfx906_narrow_mmvq(int type'
    stub = between(original[fc.NARROW], sig, '    const auto* W =') + '    return type == 8;\n}'
    cached = between(n, 'struct Fc216Narrow {', '\n}\nbool gfx906_fc216_narrow_ready()')
    gate = fn(n, 'bool gfx906_fc216_narrow_ready()')
    selector = between(n, sig, '    const auto* W =')
    routes.write_text(sub(routes.read_text(), stub, cached + '\n' + gate + '\n' + selector +
                          '    if (type == 8 && w) record_narrow(w, x, y, n_in, n_out, T, stream);\n'
                          '    return type == 8;\n}'))

    # The original wave body returns a product to an outer addition. Simulate both
    # a rounded product and a contracted multiply-add, separately, on both paths.
    prim = work / 'primitives.inc'
    src = sub(prim.read_text(), ' x, int iqs) {\n        int sumi', ' x, int iqs, float acc) {\n        int sumi')
    prim.write_text(sub(src, 'return r.d0 * d1 * float(sumi);', 'return wave_sum(r.d0 * d1, float(sumi), acc);'))
    math = work / 'math.inc'
    src = sub(math.read_text(), 'tmp[j][i] += F::apply(', 'tmp[j][i] = F::apply(')
    math.write_text(sub(src, ' + kby, kqs);', ' + kby, kqs, tmp[j][i]);'))

    # Expand fixed shuffle stages, retaining their masks, operands and order.
    check('return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (Bit << 10) | 31));' in m,
          'lane permutation')
    combine = fn(m, 'template<int Bit>\n__device__ __forceinline__ float fc216_sum(')
    combine = sub(combine, 'float mine, float send, int flip', 'float mine, float other, int flip')
    combine = sub(combine, '    const float other = fc216_xor<Bit>(send);', '')
    fold = fn(m, 'template<int M, int Bit>\n__device__ __forceinline__ void fc216_fold(')
    fold = fold[fold.index('    const bool high'):fold.rindex('}')]
    fold = sub(fold, 'mine, peer, flip', 'mine, co_await shuffle(peer, Bit, 64), flip')
    if halves:
        prefix = '__global__ __attribute__((amdgpu_waves_per_eu(5))) void'
        k = sub(fn(m, prefix + ' fc221_kernel('), prefix, 'Lane')
        k = sub(k, 'int weights[4];', 'count_load(p, 4*h); count_load(p, 4*h+2);\n        int weights[4];')
        # A partial dot has at most 16 signed byte products. All sums fit exactly in FP32.
        k = sub(k, '__builtin_amdgcn_ds_swizzle(send, (16 << 10) | 31)',
                'int(co_await shuffle(float(send), 16, 64))')
        parts = 2
        reductions = ((1, 'first'), (16, 'first'), (2, 'last'), (4, 'last'), (8, 'last'))
    else:
        k = sub(fn(m, '__global__ void fc216_kernel('), '__global__ void', 'Lane')
        k = sub(k, 'int weights[8];', 'count_full(p);\n        int weights[8];')
        parts = 4
        reductions = ((1, 'first'), (4, 'last'), (8, 'last'))
    barrier = 'asm("" : "+v"(dx));'
    check(k.count(barrier) == 1+int(halves), 'scale conversions')
    k = k.replace(barrier, 'static_assert(std::is_same_v<decltype(dx), float>);')
    slot = f'first[j * {parts} + part]'
    k = sub(k, slot+' += dw * dx * float(e);', f'{slot} = wave_sum(dw * dx, float(e), {slot});')
    k = sub(k, 'fmaf(float(e) * dx, dw, 0.0f);', 'wrong_scale ? float(e) * (dx * dw) : fmaf(float(e) * dx, dw, 0.0f);')

    def inline_fold(match):
        length, bit, arr, flip = match.groups()
        return (f'{{ constexpr int M = {length}, Bit = {bit}; float* v = {arr};\n' +
                fold.replace('64), flip)', '64), ' + flip + ')') + '}')

    k, count = re.subn(r'fc216_fold<(\d+), (\d+)>\((first|last), g, (g|flip)\);', inline_fold, k)
    check(count == (4 if halves else 5), 'fold count')
    for bit, arr in reductions:
        k = sub(k, f'fc216_sum<{bit}>({arr}[i], {arr}[i],',
                f'fc216_sum<{bit}>({arr}[i], co_await shuffle({arr}[i], {bit}, 64),')
    (work / 'kernel216.inc').write_text(combine + '\n' + k + '\n')
    launch = fn(m, 'void native_fc216_hidden(')
    launch = sub(launch, 'fc216_kernel<<<256, 128, 0, s>>>(w, x, y)', 'record216(256, 128, 0, s, w, x, y)')
    if halves:
        launch = sub(launch, 'fc221_kernel<<<512, 128, 0, s>>>(w, x, y)', 'record216(512, 128, 0, s, w, x, y)')
    (work / 'launch216.inc').write_text(launch + '\n')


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
        print('PASS  three-row mixed projection resource and matrix counts')
        return
    check(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp / 'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env, original, new, apply = stage(tmp, work, args.strata, cc)
        extract(work, env, original, new)
        cpu = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'GIT_'))}
        cpu.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / 'modules'))
        fc.run(work, cpu, cpu.get('CXX', 'clang++'), args.sanitize, original, new, 64, mixed=True)
        if args.inputs:
            fc.build(tmp, work, env, cc, args.inputs.resolve(), apply, verify_mixed=verify)


if __name__ == '__main__':
    main()
