#!/usr/bin/env python3
"""Offline CPU replay of the FC210 patch on the local Strata 0067 source slice."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess as sp
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import qwen4_single189 as q

GEN = Path('engine/src/program/generate.cpp')
GEN_OID = '49f8d5b56e0ac31b911282872e58dddaefad0d1d'

ROOT = Path(__file__).resolve().parent
PATCH = ROOT / 'qwen4-fc210.patch'
MTP = 'src/core/mtp.cpp'
CUDA = 'src/kernels/cuda/'
MM, WIDE, NARROW, TC, RDNA = [CUDA + s + '.cu' for s in (
    'native_mmvq', 'gfx906_wide', 'gfx906_narrow', 'dense_i8_tc', 'rdna_mmvq')]
INC = 'include/strata/'
MH, WH, NH, FINITE = [INC + s + '.hpp' for s in (
    'core/mtp', 'kernels/gfx906_wide', 'kernels/native_mmvq', 'kernels/q8_1_finite')]
BASE = {
    MH: 'a6c0607d318bf5a02556c97014a647bc3174c987', WH: '52bcf032778b48a153c865664f3e85b7600894df',
    NH: '5d2b1e9310a7e49c196c3bc695934507793b76f1', MTP: '6f737a581944cd8da623762cb444852c1aee463b',
    WIDE: '6c9c7f153eba7b3987f80cad7b7da0290cd80f88', MM: '213cc578dd69e7c7b8f6789f23b2ffad80344781',
}
INPUTS = {
    **BASE, NARROW: 'cf18c29961e74c60592396cef763ab644aabc52a', TC: 'c30edade1e1e56eb3066a76d5137301f7bc4f03d',
    RDNA: '94b5a8c6aaacdf0ee2ad9fc7be9a430ab5beb2d2', FINITE: '81022bb30c8f386abcc1b3c1ce5097bd47518ced',
    INC + 'core/geometry.hpp': '7d24bf8820e2392ef8f68191b467c075d9e731c9',
    INC + 'core/geometries/q4_lite.hpp': '03506df5b9074b6ce92a14d11447fffe742495eb',
    INC + 'core/geometry_checks.hpp': '239bef658f99addcf58e00c808ca7933d00008a7',
    INC + 'kernels/gfx_arch.hpp': '847d7a792e0ef8eb21a15d660ea7956a1b543fb2',
    INC + 'kernels/window_limits.hpp': '8826446079aff457c57faff894a1da62e8201e89',
    INC + 'core/dispatch_stats.hpp': '3323be6373e8a4f5a429ee00cdea0a53d199b7fb',
    INC + 'artifact/model_family.hpp': '3c4fdd19a481b368414135adde2bb8f4487ddc06',
}
FLAG = 'STRATA_GFX906_FC210'


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def stage(work, env):
    engine = work / "engine"
    data = PATCH.read_bytes()
    def apply(*args):
        return sp.check_output(['git', 'apply', '--no-index', '--whitespace=error-all', *args, '-'],
                               input=data, cwd=work, env=env)
    paths = [line.split('\t')[-1] for line in apply('--numstat').decode().splitlines()]
    check(paths == ['engine/' + p for p in sorted(BASE)], 'unexpected patch scope')
    old = {}
    for p, oid in INPUTS.items():
        b = (engine / p).read_bytes()
        check(blob(b) == oid, 'wrong 0067 input: ' + p)
        old[p] = b.decode()
    apply('--check')
    apply()
    new = {p: (work / 'engine' / p).read_text() for p in BASE}
    ids = re.findall(rb'^index [a-f0-9]{40}\.\.([a-f0-9]{40}) 100644$', data, re.M)
    check([blob(new[p].encode()).encode() for p in sorted(BASE)] == ids, 'wrong trial blobs')
    apply('-R')
    check(all((work/'engine'/p).read_bytes() == old[p].encode() for p in BASE), 'inexact reversal')
    apply()
    print('PASS  pinned inputs, six-file scope, apply/reverse byte identity and reapply', flush=True)
    return old, new, apply


def between(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i + len(a))]


def fn(s, start):
    i = s.index(start)
    # Top-level definitions in this pinned slice end with an unindented brace.
    return s[i:s.index('\n}', i) + 2]


def sub(s, a, b):
    check(s.count(a) == 1, 'source drift: ' + a)
    return s.replace(a, b)


def extract(work, old, new):
    def save(name, *parts):
        (work / (name + '.inc')).write_text('\n'.join(parts) + '\n')
    # Isolate the default suffix expansion and the allocation expression.
    # Other generator options can change the capacity before loading MTP.
    gen = (work / GEN).read_text()
    save('suffix_default', re.search(r'    int suffix_draft = \d+;', gen).group())
    save('capacity', between(gen, '    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0)', '    // --lookup-max-t'),
         re.search(r'^        const int mtp_t = o.pipeline_windows .*;', gen, re.M).group())
    check('mtp.load(o.mtp,' in gen and 'ss, mtp_t, err, o.mtp_window)' in gen, 'MTP load capacity')
    m, w, a = new[MM], new[WIDE], new[MTP]
    # The patch must not touch device code, the layout policy or the quantizer.
    for p, tag in ((MM, 'void native_q8_0_mmvq('), (MM, 'void native_mmvq('),
                   (MM, 'void wave_launch_n('), (MM, 'void wave_launch('),
                   (MM, 'void native_quantize_q8_1('), (MM, 'void small_mmvq('),
                   (MM, 'struct SmallTraits<Q80Block, 8>'), (MM, 'void native_mmvq_wave_kernel('),
                   (MM, 'void native_quantize_q8_1_kernel('), (MTP, 'bool MtpDrafter::record_front_slots('),
                   (MTP, 'bool MtpDrafter::record_forward('), (MTP, 'bool MtpDrafter::load(')):
        check(fn(old[p], tag) == fn(new[p], tag), 'original changed: ' + tag)
    check('native_q8_1_bytes((int) (NH * HD), 8)' in a and
          'hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);' in a,
          'scratch shape changed')
    cap = fn(a, 'bool MtpDrafter::capture_round(')
    check(cap.index('if (exec) return true;') < cap.index('const void* const fc210') <
          cap.index('cudaStreamBeginCapture(') < cap.index('record_front(T, 0, cs_, err, fc210)') and
          'return record_front(T, row0, cs, err, nullptr);' in a, 'capture scope')
    check('if (!mtp_catchup_all()) T = a + 1;' in a, 'accepted width changed')
    save('feature', between(a, '#if defined(STRATA_TEST_FC210)', '\n\n#include <algorithm>'))
    save('gate', between(cap, '#if defined(STRATA_MTP_FC210)', '    g_mp.init();'),
         '#if defined(STRATA_MTP_FC210)\nreturn fc210;\n#else\nreturn nullptr;\n#endif')
    save('weights', *(fn(a, tag).replace('MtpDrafter::', '') for tag in (
        'const void* MtpDrafter::q8(', 'const void* MtpDrafter::wq(', 'bool MtpDrafter::top2_env()')),
         fn(a, 'bool mtp_catchup_all()'))
    save('tensor', re.search(r'    struct Tensor \{.*\};', new[MH]).group())
    loop = '        for (int c0 = 0; c0 < T * HC; c0 += 8) {'
    end = '        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);'
    control = between(old[MTP], loop, end)
    candidate = between(a, '#if defined(STRATA_MTP_FC210)\n        if (fc210', end)
    check(candidate.endswith(control), 'changed fallback')
    save('control', control)
    save('candidate', candidate)
    save('primitives', between(m, 'constexpr int QK = 256;', 'struct Q5KBlock'),
         re.search(r'^constexpr int MAX_NCOLS = .*', m, re.M).group(),
         fn(m, 'struct Q81Block') + ';', fn(m, 'struct Q80Block') + ';',
         between(old[FINITE], 'constexpr float kHalfMax', '}  // namespace strata::kernels'),
         fn(m, 'int load_int_b2('), 'template<typename Weight, int Qi> struct SmallTraits;',
         'template<> ' + fn(m, 'struct SmallTraits<Q80Block, 8>').replace(
             '        W r;', '        count_load(w, iqs);\n        W r;') + ';',
         between(m, 'void validate_shape(', 'void launch_check()'), fn(m, 'std::size_t native_q8_1_bytes('))
    # Inline the two real warp reductions so each lane can suspend at its shuffles.
    quant = fn(m, 'void native_quantize_q8_1_kernel(').replace('void native_', 'Lane native_')
    for op, start, assignment in (('max', 'fabsf(xi)', 'const float amax = warp_max(fabsf(xi));'),
                                  ('sum', 'xi', 'const float sum = warp_sum(xi);')):
        var = 'amax' if op == 'max' else 'sum'
        reduce = between(fn(m, 'float warp_' + op + '(float x)'), '#pragma unroll', '    return x;')
        reduce = re.sub(r'\bx\b', var, reduce)
        quant = sub(quant, assignment, 'float ' + var + ' = ' + start + ';\n' + reduce)
    quant = quant.replace('return;', 'co_return;').replace('__shfl_xor_sync(0xffffffff, ', 'co_await shuffle(')
    wave = fn(m, 'template<typename F, int NCOLS, int R, int WPB = 4>')
    wave = wave.replace('__global__ void', 'Lane').replace('return;', 'co_return;')
    wave = sub(wave, '__shfl_xor(v, off, 64)', 'co_await shuffle(v, off, 64)')
    save('math', quant, wave)
    # Stop at the launch point of rejected routes. Only the two wave kernels run on the CPU.
    n = between(old[NARROW], 'bool gfx906_narrow_mmvq(int type', '    const auto* W =')
    check('case 8: GO(nd::Q80' in old[NARROW] and 'case 8: dense_launch<DQ8>' in w, 'Q8 routes')
    wide = between(w, 'bool gfx906_wide_mmvq(int type', '    const auto st =')
    save('routes', fn(old[TC], 'int current_cc()'), fn(old[TC], 'bool dense_i8_tc_supported()'),
         fn(old[TC], 'bool dense_i8_tc_decode_enabled()'), fn(m, 'static int dense_i8_tc_min_t()'),
         fn(old[NARROW], 'bool on(const char* e)').splitlines()[0], n + '    return type == 8;\n}',
         fn(w, 'inline int env_min_t('), fn(w, 'int gfx906_fc210_dense_min_t()'),
         wide + '    return type == 8;\n}',
         re.search(r'bool rdna_q80_wmma_mmvq\(const void\*, .*return false; \}', old[RDNA]).group(),
         between(m, 'struct Q8Packed {', 'template<int NCOLS>\nvoid q8_packed_launch'),
         re.search(r'^bool g_wave_off = .*', m, re.M).group(), fn(m, 'bool native_fc210_wave_ready('))
    launch = fn(m, 'template<typename F, int NCOLS>\nvoid wave_launch_n(')
    launch = launch[:launch.index('    if constexpr')] + launch[launch.index('    static const int layout ='):]
    launch = launch.replace('native_mmvq_wave_kernel<F, NCOLS, ', 'record_wave<F, NCOLS, ')
    launch = launch.replace('><<<b2, ', '>(b2, ').replace('0, s>>>(w, ', '0, s, w, ')
    small = between(m, 'template<typename Weight, int Qi>\nvoid small_mmvq(', '    if (ncols > 1)')
    common = fn(m, 'void native_mmvq(')
    common = common[:common.index('    switch (ggml_type)')] + '    switch (ggml_type) {\n' + \
        re.search(r'    case 8: native_q8_0_mmvq.*', common).group() + '\n    default: std::abort();\n    }\n}'
    save('dispatch', launch, fn(m, 'template<typename F>\nvoid wave_launch('),
         between(m, '#define STRATA_WAVE_MMVQ(...)', '#else'), small + '    std::abort();\n}',
         fn(m, 'void native_q8_0_mmvq('), common, fn(m, 'void native_quantize_q8_1('))


def run(work, env, compiler, sanitize, old, new, width_limit, paired=False, mixed=False, halves=False):
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    cmd = [compiler, '-std=c++20', '-ffp-contract=off', '-fno-strict-aliasing', '-UNDEBUG',
           '-I.', '-Igeo', '-Iengine/include', '-Wno-pass-failed']
    def call(args, **kw):
        return sp.run(args, cwd=work, env=env, check=True, **kw)
    # Keep the original three implementation files token-identical with FC210 compiled out.
    # This preprocesses their bodies without SDK includes, not the complete HIP objects.
    def tokens(src, opts):
        src = re.sub(r'^\s*#include .*$', '', src, flags=re.M)
        return call([*cmd, *opts, '-E', '-P', '-x', 'c++', '-'], text=True, input=src, stdout=sp.PIPE).stdout.split()
    for define, arch, width, expect in ((None,1,64,False), (0,1,64,False), (2,1,64,False), (1,0,64,False),
                                        (1,1,8,False), (1,1,12,False), (1,1,16,True), (1,1,32,True), (1,1,64,True)):
        opts = ['-DSTRATA_HIP_GFX906=1'] if arch else []
        if define is not None:
            opts.append('-DSTRATA_TEST_FC210=' + str(define))
        opts.append('-DSTRATA_VERIFY_MAX_T=' + str(width))
        for p, marker in ((MTP, 'STRATA_GFX906_FC210'), (MM, 'native_fc210_wave_ready'),
                          (WIDE, 'gfx906_fc210_dense_min_t')):
            defs = opts + (['-D__HIPCC__=1'] if p != MTP else [])
            trial = tokens(new[p], defs)
            check((marker in ' '.join(trial)) == expect, 'wrong compile gate: ' + p)
            if not expect:
                check(tokens(old[p], defs) == trial, 'compiled-out drift: ' + p)
    print('PASS  nine build-gate configurations and disabled implementation bodies', flush=True)
    if mixed:
        for value in (0, 1, 2):
            for path, target in ((MTP, 'STRATA_GFX906_FC216'), (MM, 'native_fc216_hidden'),
                                 (NARROW, 'gfx906_fc216_narrow_ready')):
                opts = ['-DSTRATA_HIP_GFX906=1', '-DSTRATA_VERIFY_MAX_T=64', '-DSTRATA_TEST_FC210=1',
                        '-DSTRATA_TEST_FC216=' + str(value)]
                if path != MTP:
                    opts.append('-D__HIPCC__=1')
                check((target in ' '.join(tokens(new[path], opts))) == (value == 1), 'mixed gate: ' + path)
    if halves:
        for parent in (0, 1):
            for value in (0, 1, 2):
                defs = ['-DSTRATA_HIP_GFX906=1', '-DSTRATA_VERIFY_MAX_T=64', '-DSTRATA_TEST_FC210=1',
                        '-D__HIPCC__=1', f'-DSTRATA_TEST_FC216={parent}', f'-DSTRATA_TEST_FC221={value}']
                code = ' '.join(tokens(new[MM], defs))
                check(('fc221_kernel' in code) == (parent == 1 and value == 1) and
                      ('fc216_kernel' in code) == (parent == 1 and value != 1), 'wrong half-block gate')
    call([*cmd, '-DSTRATA_HIP_GFX906=1', '-DSTRATA_TEST_FC210=1', '-DSTRATA_VERIFY_MAX_T=' + str(width_limit),
          *(['-DSTRATA_TEST_FC212=1'] if paired else []),
          *(['-DSTRATA_TEST_FC216=1'] if mixed else []),
          *(['-DSTRATA_TEST_FC221=1'] if halves else []),
          '-O2', *flags, ROOT/'qwen4_fc210.cpp', '-o', 'check'])
    runtime = 'STRATA_GFX906_FC216' if mixed else FLAG
    cases = [({} if v is None else {runtime: v}, 'yes' if v == '1' else 'no')
             for v in (None, '', '0', '01', '10', '1 ', 'true', '1')]
    cases.extend(({runtime: '1', 'STRATA_' + key: v}, expect) for key, v, expect in (
        ('UBTREE', '1', 'no'), ('UBTREE', '4', 'no'), ('UBTREE', '0', 'yes'),
        ('MTP_TOP2', '1', 'no'), ('MTP_CATCHUP_ALL', '1', 'no'),
        ('GFX906_MMVQ_R', '1', 'no'), ('GFX906_MMVQ_WPB', '4', 'no'), ('GFX906_MMVQ_LAYOUT', '0', 'no'),
        ('MMVQ_WAVE', '0', 'cached-wave'), ('GFX906_WIDE_DENSE_MIN_T', '8', 'cached-wide'),
        ('GFX906_WIDE_DENSE_MIN_T', '1', 'no'), ('GFX906_WIDE_DENSE_MIN_T', '9', 'yes'),
        ('GFX906_WIDE_DENSE', '0', 'yes')))
    if mixed:
        cases.extend([({FLAG: '1'}, 'four-only'),
                      ({runtime: '1', 'STRATA_GFX906_NARROW_DENSE': '0'}, 'cached-narrow'),
                      ({runtime: '1', 'STRATA_GFX906_NARROW_TYPES': '8'}, 'no'),
                      ({runtime: '1', 'STRATA_GFX906_NARROW_TYPES': '12,13'}, 'no')])
    for settings, mode in cases:
        sp.run(['./check', mode], cwd=work, env={**env, **settings}, check=True, timeout=30)
    print(f'PASS  {len(cases)} independent environments including cached overrides', flush=True)
    sp.run(['./check', 'math'], cwd=work, env={**env, runtime: '1'}, check=True, timeout=180)
    if mixed:
        sp.run(['./check', 'math2'], cwd=work, env={**env, runtime: '1'}, check=True, timeout=180)
    if paired:
        for value in ('', '0', '1', '3', '4', '02', '8 ', '2', '8'):
            mode = 'math' + value if value in ('2', '8') else 'reject212'
            sp.run(['./check', mode], cwd=work, env={**env, FLAG: '1', 'STRATA_GFX906_FC212': value},
                   check=True, timeout=180)


RESOURCES = {
    # columns, text size, vector and scalar registers, kernel digest in LLVM 23.1.8
    8: (3652, 63, 23, '56f2e143decc9be6ec6b308adf9076a9067ea5d2ef36f460436de553e2b88e4a'),
    16: (6744, 127, 23, '27c0b6474e0954c29e660887e57967733d0dbe38dcd3ffb63cabb1cb3288c0df'),
}


def check_table():
    size = 2048 * (2048 // 32) * 34
    rows = ['columns,calls,launches,weight_bytes,peak_xq_bytes,text_bytes,vgpr,sgpr,isa_sha256']
    for cols, fields in RESOURCES.items():
        calls = 16 // cols
        rows.append(','.join(map(str, (cols, calls, calls * 2, calls * size, cols * 2048 // 32 * 36, *fields))))
    check((ROOT.parent / 'docs/data/qwen4-fc210.csv').read_text() == '\n'.join(rows) + '\n', 'FC210 table')
    check((8 * 16 * 256) == (16 * 2048) and size == 4456448, 'scratch or matrix size')
    print('PASS  four-row projection sizes and recorded wave64 resources', flush=True)


def build(tmp, work, env, cc, inputs, apply, verify_pair=None, verify_mixed=None, halves=False):
    from maya_ack177 import fetch_records

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    version = tool(cc.name, '--version').splitlines()[0]
    linker = sp.check_output(['ld.lld', '--version'], env=env, text=True)
    check('clang version 23.1.8' in version and 'LLD 23.1.8' in linker, 'expected LLVM and LLD 23.1.8')
    device, host = q.head.flags(q.hip.headers(tmp, inputs, env))
    plan = sp.run([cc, *device, '-###', '-c', 'engine/' + MM], cwd=work, env=env, check=True,
                  stderr=sp.PIPE, text=True).stderr
    for bc in ('ockl.bc', 'ocml.bc', 'oclc_isa_version_906.bc', 'oclc_wavefrontsize64_on.bc'):
        check(str(tmp / 'headers' / q.hip.DEVICE / bc) in plan, 'missing ' + bc)
    common = ['-Wno-deprecated-declarations', '-Wno-unused-value', '-Wno-cuda-compat', '-Wno-pass-failed',
              '-Wno-inconsistent-missing-override', '-Wno-format']
    print('PASS  nine cached inputs, gfx906 wave64,', version, flush=True)

    def verify_wave(records):
        for cols, expected in RESOURCES.items():
            token = f'Q80BlockELi8EEELi{cols}ELi2ELi2'
            r, = [v for k, v in records.items() if 'native_mmvq_wave_kernel' in k and token in k]
            check((r['text_bytes'], r['vgpr_count'], r['sgpr_count'], r['sha256']) == expected,
                  f'{cols}-column kernel changed')
            check(r['kernarg_segment_size'] == 32 and not any(r[k] for k in (
                'group_segment_fixed_size', 'private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count')),
                'unexpected scratch, shared memory, spills or arguments')

    def make(mode):
        trial = mode == 'trial'
        parent = trial or verify_pair is not None or verify_mixed is not None
        pair = trial and verify_pair is not None
        mixed = (trial or halves) and verify_mixed is not None
        defines = ['-DSTRATA_TEST_FC210=1'] if parent else []
        if pair:
            defines.append('-DSTRATA_TEST_FC212=1')
        if mixed:
            defines.append('-DSTRATA_TEST_FC216=1')
        if halves and trial:
            defines.append('-DSTRATA_TEST_FC221=1')
        names = {}
        units = [('mtp', MTP), ('wide', WIDE), ('wave', MM)]
        if verify_mixed:
            units.insert(2, ('narrow', NARROW))
        for label, path in units:
            obj = tmp / f'{mode}-{label}.o'
            print('compile', mode, label, flush=True)
            args = host if label == 'mtp' else [*device, '-cuid=qwen4_fc210_' + label]
            sp.run([cc, *args, *common, *defines,
                    '-c', 'engine/' + path, '-o', obj], check=True, env=env, cwd=work)
            names[label] = tool('llvm-nm', obj)
            raw = obj.read_bytes()
            check('elf64-x86-64' in tool('llvm-readobj', '-h', obj), 'wrong host')
            check(('fc210' in names[label].lower()) == (parent and label != 'narrow'), 'unexpected symbols')
            check((FLAG.encode() + b'\0' in raw) == (parent and label == 'mtp'), 'runtime gate')
            check(('fc212' in names[label].lower()) == (pair and label != 'wide'), 'paired symbols')
            check((b'STRATA_GFX906_FC212\0' in raw) == (pair and label == 'wave'), 'paired runtime gate')
            check(('fc216' in names[label].lower()) == (mixed and label != 'wide'), 'mixed symbols')
            check((b'STRATA_GFX906_FC216\0' in raw) == (mixed and label == 'mtp'), 'mixed runtime gate')
            if mode == 'off':
                check((tmp / f'control-{label}.o').read_bytes() == raw, 'compiled-out object drift')
            if halves and mode == 'control' and label != 'wave':
                check((tmp / f'trial-{label}.o').read_bytes() == raw, 'unrelated half-block object drift')
            if label == 'mtp':
                continue
            fat = tmp / 'unit.fat'
            co = tmp / f'{mode}-{label}.co'
            tool('llvm-objcopy', '--dump-section', '.hip_fatbin=' + str(fat), obj, os.devnull)
            tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets=' + q.h.TARGET,
                 '--input=' + str(fat), '--output=' + str(co))
            fat.unlink()
            check('AMDGCN_GFX906' in tool('llvm-readobj', '-h', co) and not tool('llvm-nm', '-u', co).strip(),
                  'wrong target or unresolved GPU symbols')
            image = co.read_bytes()
            if not trial and (not (verify_mixed or verify_pair) or label != 'wave'):
                check((tmp / f'trial-{label}.co').read_bytes() == image, 'device code changed')
            records = fetch_records(tool, co)
            expected = {'wide': 19, 'narrow': 33, 'wave': 2152 + 2 * pair + mixed}
            check(len(records) == expected[label], 'kernel coverage')
            if label == 'wave':
                verify_wave(records)
            print(label, hashlib.sha256(image).hexdigest(), len(records), flush=True)
        if parent:
            edges = [('mtp', 'wave', 'native_fc210_wave_ready'), ('wave', 'wide', 'gfx906_fc210_dense_min_t')]
            if pair:
                edges.append(('mtp', 'wave', 'native_fc212_hidden'))
            if mixed:
                edges.extend([('mtp', 'wave', 'native_fc216_hidden'), ('mtp', 'narrow', 'gfx906_fc216_narrow_ready')])
            for caller, provider, key in edges:
                sym, = re.findall(r' U (\w+' + key + r'\w+)', names[caller])
                check(' T ' + sym + '\n' in names[provider], 'unmatched symbol ' + key)

    make('trial')
    apply('-R')
    make('control')
    apply()
    make('off')
    if verify_pair:
        verify_pair(tool, tmp / 'control-wave.co', tmp / 'trial-wave.co')
    elif verify_mixed:
        verify_mixed(tool, tmp / 'control-wave.co', tmp / 'trial-wave.co', tmp / 'control-narrow.co')
    else:
        print('PASS  three original objects reproduced with trial disabled, both GPU images identical across all arms')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', type=Path)
    parser.add_argument('--max-t', type=int, choices=(16, 32, 64), default=64, help='CPU harness build limit')
    args = parser.parse_args()
    check_table()
    if not args.strata:
        check(not (args.inputs or args.clang or args.sanitize or args.max_t != 64), 'provide --strata')
        return
    check(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    check(not args.inputs or args.max_t == 64, 'the pinned HIP build uses a 64-row limit')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp / 'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        with scoped.dict(q.head.BLOBS, {GEN: GEN_OID}):
            q.head.restore(args.strata.resolve(), work, env)
        old, new, apply = stage(work, env)
        extract(work, old, new)
        cpu = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'GIT_'))}
        cpu.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / 'modules'))
        run(work, cpu, cpu.get('CXX', 'clang++'), args.sanitize, old, new, args.max_t)
        if args.inputs:
            build(tmp, work, env, cc, args.inputs.resolve(), apply)


if __name__ == '__main__':
    main()
