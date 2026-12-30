#!/usr/bin/env python3
"""Exercise the actual paired down loop and its two ordered FP32 partials, without a GPU."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_lane145_math import patched
from maya_ne143_math import HERE, kernel, part, require, slices

FLAGS = ('MAYA_USE_HIP', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_PICK271')


def prepare(work, repo, cxx):
    src, changed, preprocess = patched(work, repo, cxx, HERE / 'maya-pick271.patch')
    start = '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && DS4_TEST_PICK271'
    addition = part(changed, start, '#endif\n') + '#endif\n'
    require(changed.count(start) == 1 and changed.replace(addition, '') == src, 'unexpected edit')
    before, after = [kernel(code, 'down_kernel') for code in (src, changed)]
    controls = [(*FLAGS[:-1], FLAGS[-1] + '=' + n) for n in ('0', '2')]
    controls.append((*FLAGS[:2], '__gfx908__', FLAGS[-1]))
    controls.extend(tuple(f for f in FLAGS if f != omit) for omit in FLAGS)
    for flags in controls:
        require(preprocess(before, flags).split() == preprocess(after, flags).split(), 'different fallback')
    original = preprocess(before, ())
    active = preprocess(after, FLAGS)
    pick = 'odd ? bd[i] : ad[i]'
    require(active.count(pick) == 1 and pick not in original, 'missing accumulator selection')
    condition = part(active, 'if constexpr (PAIR && RP == 1', ') {') + ')'
    # Count the actual calls to the candidate branch. This also distinguishes
    # a disabled build from two matching control executions.
    active = active.replace('const float sum = fma_no_contract(', '++selected; const float sum = fma_no_contract(')
    require(active.count('++selected;') == 1, 'selection instrumentation')
    bad = active.replace(pick, 'odd ? ad[i] : bd[i]')
    common = slices(src, (work/'ds4_iq.cuh').read_text(), (work/'ggml-common.h').read_text())
    prefix = common[:common.index('template <int T, int NE,')]
    shim = (HERE / 'maya_ne143_math.cpp').read_text().partition('constexpr int embd =')[0]
    require(shim.count('#include "kernels.inc"') == 1, 'serial lane harness')
    (work / 'serial.inc').write_text(shim)
    (work / 'kernels.inc').write_text('\n'.join((
        prefix, 'static size_t selected;',
        'constexpr bool enabled(int T, int NE, int RP, bool AH, int RW, bool PS, bool PAIR) {',
        'return ' + condition.removeprefix('if constexpr ') + '; }',
        'namespace control {', original, '}', 'namespace trial {', active, '}',
        'namespace reversed_addend {', bad, '}',
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-pick271-') as name:
        work = Path(name).resolve()
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', GIT_CEILING_DIRECTORIES=str(work.parent),
                          TMPDIR=name, CLANG_MODULE_CACHE_PATH=str(work/'cache'))
        cxx = shlex.split(os.environ.get('CXX', 'c++'))
        prepare(work, args.maya.resolve(), cxx)
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if args.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        exe = work / 'cpu'
        sp.run([*cxx, *flags, '-I', work, HERE / 'maya_pick271_math.cpp', '-o', exe], cwd=work, check=True)
        sp.run([exe], cwd=work, check=True)
    print('PASS  pick271 seven compile guards and patch reversal')


if __name__ == '__main__':
    main()
