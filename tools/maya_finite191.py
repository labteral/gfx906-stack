#!/usr/bin/env python3
"""Compare all four pinned DeepSeek router entry points on finite and exceptional scores."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_route190 import SOURCE, TOOLS, blob, function, require

PATCH = TOOLS/'maya-finite191.patch'
PREFIX = '__global__ void __launch_bounds__(512) '
NAMES = ['route_kernel', 'route_publish_kernel', 'route_ahead_kernel', 'route_pair_kernel']


def simulate(work, repo, sanitize):
    header = blob(repo, SOURCE+'h').decode()
    request = [re.search(r'^constexpr int ' + name + r' = [^;]+;', header, re.M)[0]
               for name in ('kWin', 'kPicks', 'kMaxDim', 'kAhead1', 'kVlRows')]
    request.extend(function(header, 'struct '+name+' {')+';' for name in ('VlBits', 'Req', 'RoutePair'))
    (work/'request.inc').write_text('\n'.join(request)+'\n')
    src = work/SOURCE
    src.parent.mkdir(parents=True)
    raw = blob(repo, SOURCE)
    src.write_bytes(raw)
    apply = ['git', 'apply', '--no-index', '--whitespace=error-all']
    sp.run([*apply, PATCH], cwd=work, check=True)
    patched = src.read_bytes()
    sp.run([*apply, '-R', PATCH], cwd=work, check=True)
    require(patched != raw == src.read_bytes(), 'patch reversal')
    cxx = shlex.split(os.environ.get('CXX', 'clang++'))

    def fragment(code, flags):
        code = code.decode()
        router = code.index('// ---------------------------------------------------------------- the router')
        prefix = code[router:code.index(PREFIX+'route_kernel(', router)]
        texts = [prefix, function(code, '__device__ __forceinline__ unsigned route_keep(')]
        texts.extend(function(code, PREFIX+name+'(') for name in NAMES)
        return sp.check_output([*cxx, '-std=c++20', '-E', '-P', '-x', 'c++', *flags, '-'],
                               input='\n'.join(texts), cwd=work, text=True).strip()

    hip, gpu, switch = '-DMAYA_USE_HIP=1', '-D__gfx906__=1', '-DDS4_TEST_FINITE191=1'
    original = fragment(raw, [hip, gpu])
    for flags in ([hip, gpu], [hip, gpu, '-DDS4_TEST_FINITE191=0'], [hip, switch], [gpu, switch]):
        require(fragment(patched, flags) == original, 'disabled kernel drift')
    trial = fragment(patched, [hip, gpu, switch])
    require(trial.count('__builtin_inff()') == 14 and trial.count('__builtin_popcount(nf)') == 2,
            'check score masks, removed values and valid counts')
    for label, src in [('control', original), ('trial', trial)]:
        body = src.replace(PREFIX, 'Lane ').replace('return;', 'co_return;')
        require(body.count('Lane route_') == 4, 'kernel extraction')
        (work/(label+'.inc')).write_text(body+'\n')
    extra = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    sp.run([*cxx, '-std=c++20', '-O2', '-ffp-contract=off', '-fno-strict-aliasing', '-I.', *extra,
            TOOLS/'maya_finite191.cpp', '-o', 'check'], cwd=work, check=True)
    print('PASS  pinned router bodies, reversal and four disabled guards', flush=True)
    sp.run([work/'check'], cwd=work, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        simulate(Path(td).resolve(), args.maya.resolve(), args.sanitize)
