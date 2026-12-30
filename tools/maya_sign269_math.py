#!/usr/bin/env python3
"""Replay the gfx906 IQ2_XXS sign selectors on CPU. No GPU or model."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_lane145_math import HERE, function, part, patched, require

FLAGS = ('MAYA_USE_HIP', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_SIGN269')
PATCH = HERE / 'maya-sign269.patch'


def extract(work, repo, cxx):
    src, changed, preprocess = patched(work, repo, cxx, PATCH)
    marker = '__global__ void __launch_bounds__(kThreads) down_kernel('
    before, after = (function(s, marker) for s in (src, changed))
    helper = part(changed, '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && DS4_TEST_SIGN269',
                  '// ---------------------------------------------------------------- token / window experts')
    require(changed.replace(helper, '').replace(after, before) == src, 'unexpected edit outside down')
    controls = [(*FLAGS[:-1], 'DS4_TEST_SIGN269=' + v) for v in ('0', '2')]
    controls.append((*FLAGS[:2], '__gfx908__', FLAGS[-1]))
    controls.extend(tuple(f for f in FLAGS if f != omit) for omit in FLAGS)
    for flags in controls:
        require(preprocess(before, flags).split() == preprocess(helper + after, flags).split(),
                'changed fallback ' + str(flags))

    active = preprocess(after, FLAGS)
    selected = part(active, 'constexpr bool sign269 =', ';') + ';'
    load = part(active, 'if constexpr (sign269)', 'loaded = true;')
    use = part(active, 'Sub sd;', 'pd = nd;')
    require(active.count('if constexpr (sign269)') == 2 and load.count('load_tab_k<T, CT>') == 1
            and use.count('unpack269(d, kb, tab, sd)') == 1, 'unexpected call sites')
    stripped = active.replace(selected, '').replace(load, 'load_tab_k<T, CT>(tab); ').replace(
        use, 'Sub sd; pd.get(d, kb, tab, sd); ')
    require(stripped.split() == preprocess(before, FLAGS).split(), 'changed loop outside unpack')
    # The host copies uint64_t table entries into typed storage before indexing.
    ptr = '(const uint32_t*) iq2xxs_grid'
    require(load.count(ptr) == 1, 'expected grid load')
    return '\n'.join((
        preprocess(helper, FLAGS),
        'constexpr bool select269(int T, int NE, int RP, bool AH, int RW, bool PS, bool PAIR) {',
        selected.removeprefix('constexpr '), 'return sign269; }',
        'void load269(uint32_t* tab) {',
        'constexpr int T = kIQ2_XXS; constexpr bool CT = false, sign269 = true;',
        'const auto words = std::bit_cast<std::array<uint32_t, 512>>(iq2xxs_grid);',
        load.replace(ptr, 'words.data()'), '}',
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        code = extract(work, args.maya, cxx)
        require(code.count('__popc(sg) << 30') == 1, 'parity marker')
        (work / 'decode269.inc').write_text(code)
        cmd = [*cxx, '-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off', '-I', work]
        if args.sanitize:
            cmd += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        exe = work / 'replay'
        for bad in (False, True):
            if bad:
                (work / 'decode269.inc').write_text(code.replace('__popc(sg) << 30', '__popc(sg) << 29'))
            sp.run([*cmd, HERE / 'maya_sign269_math.cpp', '-o', exe], cwd=work, check=True)
            result = sp.run([exe], cwd=work)
            require(result.returncode == (2 if bad else 0), 'wrong parity accepted' if bad else 'sign replay failed')
    print('PASS  sign269 patch reversal, seven guards and rejected parity shift')


if __name__ == '__main__':
    main()
