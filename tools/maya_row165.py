#!/usr/bin/env python3
"""Check row165 against pinned rank131 + #140 + #158 in a disposable tree.

--maya LOCAL_GIT runs synthetic CPU tests. --inputs uses existing public HIP
archives for syntax and device compiler checks. --log FILE --mode off|active checks upload
markers only. CXX overrides the compiler. --sanitize prefers Homebrew LLVM
on macOS. No model weights, GPU, downloads or performance measurements.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, require
from maya_cpu_offline import public_tree
from maya_hip_build import build_env, headers, hip_flags
from maya_ne143 import ARCH
from maya_q6 import function, part, slices
import maya_scope158 as scope
import maya_query165 as isa

PATCH = HERE / 'maya-row165.patch'
ROLE = 'wq_b_row165'


def coverage(lines, active):
    scope.coverage(lines, 'wq_b' if active else 'off', 'row165')


def loader(tmp, ds, base, host, flags, env):
    # Reuse the #158 allocation/copy spies, including failures. Only the two
    # byte probes in the test fixture need to know about the new row layout.
    before = base.replace(part(base, '    // Input is a private host staging buffer.', '#endif'),
                          part(host, '    // Row165 is private', '#endif'))
    scope.fixture(tmp, ds, before, host, flags, env)
    probe = (HERE / 'maya_scope158.cpp').read_text()
    probe = probe.replace('constexpr size_t step = 210;', 'constexpr size_t step = 1050;')
    old = part(probe, '            check(w[p] == (want', '\n')
    probe = probe.replace(old, '''            if (want && !fail_alloc) {
                size_t lead = (64 - (offset + p) % 64) % 64;
                check(w[p+lead] == 0x21 && w[p+1040] == 0xa5, "row bytes");
            } else check(w[p] == 0x31, "unchanged bytes");''')
    require('step = 1050;' in probe, 'unexpected upload fixture')
    (tmp / 'probe.cpp').write_text(probe)
    sp.run([*flags, 'probe.cpp', '-o', 'probe'], cwd=tmp, env=env, check=True)
    cases = [(v, ROLE) for v in (None, '', '0', '01', '11', '1 ', 'true', '1')]
    cases += [('1', v) for v in (None, '', 'all', 'wo_b', 'wq_b', 'wo_b_row162', ROLE+' ', ROLE.upper())]
    attempts = 0
    for value, role in cases:
        active = value == '1' and role == ROLE
        settings = {k:v for k, v in ((scope.FLAG, value), (scope.SCOPE, role)) if v is not None}
        p = sp.run([tmp / 'probe', 'wq_b' if active else 'off'], cwd=tmp, env={**env, **settings},
                   stdout=sp.PIPE, stderr=sp.PIPE)
        if p.returncode:
            sys.stderr.buffer.write(p.stderr)
            raise ValueError('upload fixture failed')
        lines = p.stderr.splitlines(keepends=True)
        coverage(lines, active)
        require(len(lines) == (40 if active else 0) and int(p.stdout) == (134 if active else 80),
                'unexpected loader coverage')
        attempts += int(p.stdout)
        if active:
            for bad in (lines[:-1], lines+lines[:1], lines+[b'row162\n'], lines+[b'scope158\n'],
                        [lines[0].replace(b'1280', b'8192')]+lines[1:], lines+[b'row165 ?\n']):
                try:
                    coverage(bad, True)
                except ValueError:
                    continue
                raise ValueError('accepted invalid markers')
    print(f'PASS  {attempts} simulated uploads, 40 selected wq_b layers, 6 bad captures rejected', flush=True)


def extract(tmp, ds, host):
    src, header, ref = [(ds/f).read_text() for f in ('ds4_iq.cu', 'ds4_iq.cuh', 'ds4_q6k.cuh')]
    (tmp/'reference.inc').write_text(part(host, '    static void pack_q6_140(', '#endif') +
                                     function(ref, 'inline float q5k_f16_host(') +
                                     function(ref, 'inline void q6k_values('))
    (tmp/'kernels.inc').write_text(slices(src, header))
    # Retain the #140 CPU intrinsics, inverse and numerical checks. The old
    # layout-specific inverse call is replaced by a separate row proof in C++.
    cpu = (HERE/'maya_q6.cpp').read_text()
    (tmp/'cpu.inc').write_text(part(cpu, '#include <algorithm>', '#ifndef TEST_ROW162') +
                               part(cpu, 'static void compare_block(', '#ifdef TEST_ROW162') +
                               part(cpu, '    float ref[256];', '#ifndef TEST_ROW162'))
    # Only the two Q6_K arms are compiled. Keep the actual private-tag case,
    # row guards, grouping, launch selection and both prompt kernel bodies.
    common = [
        part(header, 'constexpr int kQ2_K =', '// the dense matrices'),
        part(header, '/// Whether the routed experts', "/// The type's name"),
        part(src, 'template <> struct Ty<kIQ2_XXS>', 'template <> struct Ty<kQ6_K>'),
        part(src, 'template <> struct Ty<kQ8_0>', '\n'),
        part(src, 'bool supported(int t) {', 'const char* name(int t) {'),
        part(src, 'template <int T>\n__host__ __device__ __forceinline__ size_t row_bytes_t(', '\n\n'),
        part(src, '#if defined(DS4_TEST_Q6140) && DS4_TEST_Q6140\n#define DS4_IQ_PACKED140',
             '        case kQ8_0: F(kQ8_0)') + '        default: return false; }\n',
        function(src, 'static bool row165_ok('),
        function(src, 'template <int T, bool CT = false>\n__global__ void __launch_bounds__(kThreads) values_kernel('),
        function(src, 'template <int T>\n__global__ void __launch_bounds__(kThreads) f16_rows_kernel('),
        function(src, 'static unsigned grid_for('), function(src, 'bool f16_rows('),
        function(src, 'bool decode_values(')]
    (tmp/'prompt.inc').write_text('\n'.join(common))
    gg = (ds/'ds4_gguf.cu').read_text()
    gg_header = (ds/'ds4_gguf.cuh').read_text()
    ex = (tmp/'maya/include/maya/kernels/exl3.hpp').read_text()
    (tmp/'views.inc').write_text('\n'.join((
        'namespace x3 {', function(ex, 'struct Mat {') + ';', '}',
        part(gg_header, 'constexpr int kFmtBF16', '/// A GGUF expert layer'),
        function(gg, 'size_t type_row_bytes('), function(gg, 'size_t row_stride('),
        function(gg, 'x3::Mat view('),
        part(gg, 'void rows(const x3::Mat& m,', '    if ((m.fmt != kFmtBF16'),
        '    fail("unexpected format"); }')))
    (tmp/'dispatch.inc').write_text('\n'.join(function(src, s) for s in (
        'static int rows_a_warp(', 'static bool mv8()', 'static bool mv56()',
        'template <int T>\nvoid mv_nc(', 'bool mv(const MvJob* jobs,', 'bool mv_heads(const MvJob& b,')))


def run(opt, tmp):
    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent),
               CLANG_MODULE_CACHE_PATH=str(tmp/'cache'))
    model, ds = public_tree(tmp, opt.maya, env, True)
    project = ds.parent.parent
    files = (model, ds/'ds4_iq.cu', ds/'ds4_iq.cuh')
    clean = [f.read_bytes() for f in files]

    def apply(path, *args):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error-all', *args, path],
               cwd=project, check=True, env=env)

    apply(scope.Q6)
    apply(scope.PATCH)
    base = model.read_text()
    if opt.inputs:
        hip, _ = hip_flags(opt.clang, headers(tmp, opt.inputs, env), ARCH)
        block = isa.compile_isa(hip, project, env, tmp, 'block')
    apply(PATCH)
    host = model.read_text()
    brew = '/opt/homebrew/opt/llvm/bin/clang++'
    default = brew if opt.sanitize and sys.platform == 'darwin' and Path(brew).is_file() else 'c++'
    flags = [*shlex.split(os.environ.get('CXX', default)), '-std=c++20', '-O1' if opt.sanitize else '-O2',
             '-Werror=format', '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing']
    if opt.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    extract(tmp, ds, host)
    sp.run([*flags, '-I', tmp, HERE/'maya_row165.cpp', '-o', 'cpu'], cwd=tmp, env=env, check=True)
    sp.run([tmp/'cpu'], cwd=tmp, env=env, check=True)
    loader(tmp, ds, base, host, flags, env)
    if opt.inputs:
        for switch in ('0', '1'):
            for source in ('ds4_model.cu', 'ds4_iq.cu'):
                sp.run([*hip, '-DDS4_TEST_Q6140='+switch, '-fsyntax-only', ds/source],
                       cwd=project, check=True, env=env)
        print('PASS  gfx906 HIP syntax, loader and IQ unit, disabled and enabled')
        row = isa.compile_isa(hip, project, env, tmp, 'row')
        rows = list(isa.compare(block, row, isa.LAYOUTS))
        require(isa.table(isa.REPORT) == [{k:str(v) for k,v in r.items()} for r in rows],
                'different query compiler metrics')
        print('PASS  102 gfx906 compiler records and query load widths')
    for path in (PATCH, scope.PATCH, scope.Q6):
        apply(path, '-R')
    require(clean == [f.read_bytes() for f in files], 'row overlay reversal')
    print('PASS  exact reversal of #165, #158 and #140')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya', type=Path)
    mode.add_argument('--log', type=Path)
    parser.add_argument('--mode', choices=('off', 'active'))
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    if bool(opt.log) != bool(opt.mode) or (opt.log and (opt.inputs or opt.sanitize)):
        parser.error('use --maya with build options or --log FILE --mode off|active')
    if opt.log:
        try:
            with opt.log.open('rb') as f:
                coverage(f, opt.mode == 'active')
        except OSError:
            parser.error('cannot read process log')
        except ValueError as exc:
            parser.error(str(exc))
        print('PASS  row165 marker coverage', opt.mode)
    else:
        with tempfile.TemporaryDirectory(prefix='row165-') as name:
            run(opt, Path(name).resolve())


if __name__ == '__main__':
    main()
