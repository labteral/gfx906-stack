#!/usr/bin/env python3
"""Replay Maya's original and fold258 FP32 reductions with 64-lane CPU vectors."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ne143_math import FILES, HERE, PIN, blob, function, part, require

IQ = 'src/ds4/ds4_iq.cu'
PATCH = HERE / 'maya-fold258.patch'
GUARD = '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && (DS4_TEST_FOLD258 == 1'


def extract(original, trial):
    # Three additions only. Put both original fallback calls back to check
    # every byte of the unchanged selectors, accumulators, masks and stores.
    def strip(match):
        return match[1].partition('#else\n')[2]
    base, count = re.subn(re.escape(GUARD) + r'[^\n]*\n(.*?)#endif\n', strip, trial, flags=re.S)
    require(count == 3 and base == original, 'unexpected edit or missing fallback')
    add = function(original, '__device__ __forceinline__ float fadd_no_fma(')
    barrier = 'asm volatile("" : "+v"(r));'
    require(add.count(barrier) == 1, 'expected explicit rounding')
    loops = 'for (int i = 0; i < NE; ++i)\n                    if (i < ne) {'
    pos = trial.index(GUARD, trial.index('float* hp = &a.h[(size_t) es[i] * a.n_ff + row];'))
    gate = part(trial[pos:], GUARD, '                            if (lane == 0) *hp = act_out')
    down = part(trial[trial.index(GUARD, pos+1):], GUARD, '                        if (lane == 0) a.part')
    require(loops in trial[pos-260:pos] and loops in trial[trial.index(down)-120:trial.index(down)], 'entry masks')
    code = '\n'.join([
        '#define MAYA_USE_HIP 1\n#define __gfx906__ 1\n#define __HIP_DEVICE_COMPILE__ 1',
        '#define DS4_IQ_STRICT_FP 1',
        'constexpr int kIQ1_S = 19, kIQ2_XXS = 16;',
        add.replace(barrier, ''),
        part(original, '__device__ __forceinline__ float hip_xor16(', '#endif'),
        function(original, 'template <int RW>\n__device__ __forceinline__ float lanes_sum('),
        part(trial, GUARD, '// ---------------------------------------------------------------- token / window experts'),
        'template<int T, int NE, int RW, bool PS, bool PAIR>',
        'void gate(Wave* ag, Wave* au, int ne, Wave (*out)[3]) {',
        'constexpr bool AH = false; constexpr int RP = 1, EPI = 0;',
        loops, gate, 'out[i][0] = gv; out[i][1] = uv; } }',
        'template<int T, int NE, int RW, bool PS, bool PAIR>',
        'void down(Wave* ad, int ne, Wave (*out)[3]) {',
        'constexpr bool AH = false; constexpr int RP = 1;',
        loops, down, 'out[i][2] = v; } }',
    ])
    code = code.replace('__device__ __forceinline__ ', '').replace('const int bits =', 'const auto bits =')
    return re.sub(r'\bfloat\b', 'Wave', code)


def replay(work, repo, sanitize):
    raw = blob(repo, IQ)
    require(hashlib.sha256(raw).hexdigest() == FILES[IQ], 'unexpected Maya IQ source at ' + PIN)
    path = work / IQ
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    patch = PATCH.read_bytes()
    apply = ['git', 'apply', '--no-index', '--whitespace=error']
    sp.run(apply, cwd=work, input=patch, check=True)
    code = extract(raw.decode(), path.read_text())
    sp.run([*apply, '-R'], cwd=work, input=patch, check=True)
    require(path.read_bytes() == raw, 'patch reversal')
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    flags = ['-std=c++17', '-O2', '-ffp-contract=off', '-fno-fast-math', '-I', work]
    if sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    for arm, negative in (('GATE', False), ('DOWN', False), ('FOLD', False), ('FOLD', True)):
        (work / 'fold258.inc').write_text(code.replace('0x104', '0x103') if negative else code)
        exe = work / 'replay'
        sp.run([*cxx, *flags, '-DDS4_TEST_' + arm + '258=1', HERE / 'maya_fold258.cpp', '-o', exe],
               cwd=work, check=True)
        result = sp.run([exe], cwd=work)
        require(result.returncode == (2 if negative else 0), 'shift mutation' if negative else 'fold258 CPU mismatch')
    print('PASS  fold258 wrong shift rejected, patch reversed exactly')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        work = Path(name).resolve()
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', GIT_CEILING_DIRECTORIES=str(work.parent),
                          TMPDIR=name, CLANG_MODULE_CACHE_PATH=str(work / 'cache'))
        replay(work, args.maya.resolve(), args.sanitize)


if __name__ == '__main__':
    main()
