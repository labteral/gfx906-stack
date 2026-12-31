#!/usr/bin/env python3
"""Check optional worker timing on the restored Maya IQ body and ticket pool."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

import maya_hip_build as hip
from maya_bands313 import fixture
from maya_cpu_offline import LLAMA, TOOLS, lane_files, public_tree, require, slice_code, unpack
from maya_pair179 import native_build
from maya_prepare import TRIALS, overlay
from maya_workers317 import parse

TRIAL = TRIALS['workers317']
FLAG = TRIAL.switch
GUARD = re.compile(r'^#if defined\(DS4_TEST_WORKERS317\) && DS4_TEST_WORKERS317 == 1\n(.*?)^#endif\n', re.S | re.M)


def check_source(root, opt, env):
    model, ds = public_tree(root, opt.maya, env, bool(opt.native or opt.inputs))
    pool = ds / 'ds4_pool.hpp'
    original = model.read_text(), pool.read_text()
    lane_files(root, model.read_bytes(), ds, False)
    overlay(root, TRIAL)
    updated = model.read_text(), pool.read_text()
    for before, after, count in zip(original, updated, (2, 6), strict=True):
        require(GUARD.subn('', after) == (before, count), 'changes outside observer')
    for label, src in (('original', original[0]), ('variant', updated[0])):
        body = slice_code(src, '    void cpu_experts_iq(', '    // ... a layer of both (MXFP4')
        require(body.count('audit317') == (3 if label == 'variant' else 0), 'wrong CPU path')
        (root / f'{label}.inc').write_text(body)
    inc = root / 'pool.inc'
    def section(text):
        return slice_code(text, 'inline void cpu_relax()', '/// (DS4_FLOW_DOWN_PART)')
    require(inc.read_text().startswith(section(original[1])), 'pool fixture mismatch')
    inc.write_text(section(updated[1]) + inc.read_text()[len(section(original[1])):])
    shutil.copyfile(ds / TRIAL.include, root / TRIAL.include)
    if opt.inputs:
        cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
        prefix = hip.headers(root, opt.inputs.resolve(), env)
        flags, _ = hip.hip_flags(cc, prefix)
        unpack(opt.llama, LLAMA, root / 'llama', env, 'ggml/include')
        for switch in ('0', '1'):
            sp.run([*flags, '-I../llama/ggml/include', '-fsyntax-only', f'-D{FLAG}={switch}',
                    'src/ds4/ds4_model.cu'], env=env, cwd=ds.parent.parent, check=True, timeout=300)
        print('PASS  enabled and disabled gfx906 HIP and x86-64 verifier syntax')
    overlay(root, TRIAL, reverse=True)
    require((model.read_text(), pool.read_text()) == original, 'worker rollback')
    print('PASS  guarded IQ and pool additions, byte-exact rollback')


def run_fixture(root, opt, env):
    fixture(root, bool(opt.native))
    # Reuse the resident rows and output checks from 313. Every call must
    # retain the original number of tickets, including the monitored calls.
    source = (TOOLS / 'maya_bands313.cpp').read_text().split('int main(', 1)[0]
    source = '#define DS4_TEST_WORKERS317 1\n#include "maya_workers317.hpp"\n' + source
    source += r'''
int main() {
    using namespace maya::ds4;
    Pool team(14, {}, 20000);
    Pool small(3);
    for (int td : {19, 16}) {
        Test313 t(td);
        for (auto guard : {"", "last", "source", "order", "many", "multi",
                           "concurrent", "second_card", "geometry", "draft"})
            t.compare(team, false, 1, guard);
        t.compare(small, false, 1);
        assert(t.cases == 11 && !t.saved && t.outputs == 13 * E0);
        std::printf("%d %d %d\n", td, t.cases, t.outputs);
    }
}
'''
    path = root / 'check317.cpp'
    path.write_text(source)
    if opt.native:
        exe = native_build(root, opt.native, env, path)
    else:
        flags = ['-O1', '-fsanitize=' + opt.sanitize, '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        exe = root / 'check317'
        sp.run([opt.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', '-pthread', *flags, '-I', root,
                path, '-o', exe], cwd=root, env=env, check=True, timeout=180)
    for switch in ('0', '1'):
        settings = {**env, FLAG: switch, 'DS4_CPU_FLOW': '1', 'DS4_CPU_FLOW_CHECK': '1'}
        p = sp.run([exe], cwd=root, env=settings, text=True, capture_output=True, timeout=180)
        require(not p.returncode and p.stdout.splitlines() == ['19 11 66560', '16 11 66560'],
                f'worker parity failure {p.returncode}\n{p.stderr[-800:]}')
        if switch == '1':
            summary, _ = parse(p.stderr.splitlines())
            require((summary.batches, summary.spin_us) == (12, 20000), 'observer scope')
        else:
            require('workers317' not in p.stderr, 'observer leaked into control')
    print('PASS  22 matched cases per arm, 133120 output values, unchanged tickets, 12 monitored batches')


def compare_device(root, opt):
    from maya_fetch_hip import fetch_compiler
    compile_model = fetch_compiler(root, opt.maya, opt.device, opt.clang)
    control = compile_model('control')
    overlay(root, TRIAL)
    for switch in ('0', '1'):
        require(compile_model('probe' + switch, f'-D{FLAG}={switch}') == control, 'device code changed')
    overlay(root, TRIAL, reverse=True)
    print(f'PASS  identical gfx906 model objects, {len(control)} bytes each')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--maya', type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--native', type=Path, help='local llama.cpp repository for native projections')
    mode.add_argument('--sanitize', choices=('address,undefined', 'thread'))
    mode.add_argument('--inputs', type=Path, help='cached ROCm inputs for the full HIP syntax check')
    mode.add_argument('--device', type=Path, help='same cached inputs for device object comparison')
    ap.add_argument('--llama', type=Path, help='llama.cpp headers for --inputs')
    ap.add_argument('--clang', default='clang++')
    ap.add_argument('--cxx', default='c++')
    opt = ap.parse_args()
    require(bool(opt.inputs) == bool(opt.llama), 'use --inputs and --llama together')
    with tempfile.TemporaryDirectory(prefix='workers317-') as name:
        root = Path(name).resolve()
        env = hip.build_env(root)
        env['GIT_CEILING_DIRECTORIES'] = str(root)
        if opt.device:
            return compare_device(root, opt)
        check_source(root, opt, env)
        if not opt.inputs:
            run_fixture(root, opt, env)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit(f'FAIL  {exc}')
