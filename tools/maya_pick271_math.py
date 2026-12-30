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
from maya_ne143_math import HERE, function, kernel, part, require, slices

FLAGS = ('MAYA_USE_HIP', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_PICK271')


def staged(work, repo, cxx, control, flags, arm):
    grid = arm == 'grid296'
    wide, coded = arm == 'down293', arm in ('code294', 'grid296')
    series = (HERE / 'maya-stop272.patch', HERE / 'maya-down293.patch')
    _, trial, preprocess = patched(work, repo, cxx, *series)
    start = '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && DS4_TEST_STOP272'
    if coded:
        _, code, preprocess = patched(work, repo, cxx, *series, HERE / 'maya-code294.patch')
        (work / 'maya-code294.cuh').write_bytes((HERE / 'maya-code294.cuh').read_bytes())
        anchor = '// grid (n_embd / (8 RW RP), groups):'
        old, new = part(trial, start, anchor), part(code, start, anchor)
        require(code.replace(new, old) == trial, 'unexpected edit outside decoder')
        macro = 'DS4_TEST_CODE294'
        for layout in ('DS4_TEST_DOWN293_8K', 'DS4_TEST_DOWN293'):
            for value in (None, '0', '2', '1'):
                if layout.endswith('_8K') and value == '1':
                    continue
                opts = (*flags, layout) + ((macro+'='+value,) if value is not None else ())
                require(preprocess(new, opts).split() == preprocess(old, opts).split(), 'pair selector fallback')
        trial = code
        flags = (*flags, macro)
    helper = part(trial, start, '// grid (n_embd / (8 RW RP), groups):')
    marker = 'template <int T, int NE, int RP = 1, bool AH = false, int RW = kDnRW,'
    before, after = [function(src, marker) for src in (control, trial)]
    require(trial.replace(helper, '').replace(after, before) == control, 'down-only patch')
    knob = 'DS4_TEST_DOWN293' if wide else 'DS4_TEST_DOWN293_8K'
    active = (*flags, knob)
    guards = [(*flags, knob+'=0'), (*flags, knob+'=2'),
              tuple('__gfx908__' if x == '__gfx906__' else x for x in active)]
    guards += [tuple(x for x in active if x != omit) for omit in active if omit != 'DS4_TEST_CODE294']
    source = helper + after + '\n#ifdef DS4_IQ_DOWN293\n#error leaked scope\n#endif'
    for opts in guards:
        require(preprocess(source, opts).split() == preprocess(before, opts).split(), 'different staged fallback')
    extra = []
    if grid:
        _, eager, preprocess = patched(work, repo, cxx, *series, HERE / 'maya-code294.patch',
                                       HERE / 'maya-grid296.patch')
        new = function(eager, marker)
        require(eager.replace(new, after) == trial, 'unexpected edit outside down')
        switch = 'DS4_TEST_GRID296'
        candidate = source.replace(after, new) + '\n#ifdef DS4_IQ_GRID296\n#error leaked grid\n#endif'
        extra = [active, (*active, switch+'=0'), (*active, switch+'=2'),
                 (*flags, 'DS4_TEST_DOWN293', switch)]
        extra += [(*opts, switch) for opts in guards]
        extra += [tuple(x for x in active if x != macro) + (switch,)]
        for opts in extra:
            require(preprocess(candidate, opts).split() == preprocess(source, opts).split(), 'grid296 fallback')
        source, active = candidate, (*active, switch)
    head, sep, body = preprocess(source, active).partition(marker)
    require(sep and head.count('__builtin_amdgcn_perm(') == (4 if coded else 2) and
            'constexpr bool wide293 = ' + str(wide).lower() + ';' in head, 'missing down decoder')
    body = sep + body
    if grid:
        require('constexpr bool grid296 = fast293 && NE == 4;' in body and
                body.index('if ((int) blockIdx.x < items) fill293(tab);') < body.index('for (int it =') and
                body.count('__syncthreads();') == 2 and
                body.rindex('__syncthreads();') < body.index('__builtin_amdgcn_readfirstlane(es[0])') and
                body.count('__builtin_amdgcn_readfirstlane') == 1, 'grid296 placement')
        # Every simulated lane has already published the same slot zero.
        # Verify its value against the independent group or plan source.
        body = body.replace('__builtin_amdgcn_readfirstlane(es[0])',
                            'first296(es[0], a.grp_ptr ? a.grp_ent[mm] : mm)')
    # Each serial lane receives all group entries. The simulator checks a
    # block-wide fill separately, using the original 256 thread indices.
    tab = '__shared__ __align__(16) uint32_t tab[fast293 && wide293 ? 2 * Ty<kIQ1_S>::TAB : kTabW<T, CT>];'
    for needle, count, new in [
            (tab, 1, 'const uint32_t* tab = nullptr;'),
            ('fill293(tab);', 1+grid, 'tab = grid293();'),
            ('if ((int) threadIdx.x < ne)', 2, 'for (Dim threadIdx{}; threadIdx.x < ne; ++threadIdx.x)'),
            ('rows293[threadIdx.x].d =', 1, '++published293; rows293[threadIdx.x].d =')]:
        require(body.count(needle) == count, 'row preparation marker ' + needle)
        body = body.replace(needle, new)
    if coded:
        (work / 'decode294.inc').write_text(head)
        emulator = '#include "maya_code294_math.hpp"'
    else:
        emulator = (HERE / 'maya_perm255_math.hpp').read_text().partition('#ifdef TEST_FILL292')[0]
        emulator += '\n#define __builtin_amdgcn_perm perm255\n' + head + '\n#undef __builtin_amdgcn_perm'
    support = '\n'.join(('#include <cassert>', 'static void check(bool ok, const char*) { assert(ok); }',
                         emulator, 'static size_t published293;', 'static const uint32_t* grid293();'))
    if grid:
        support += ('\nstatic size_t broadcasts296;\n'
                    'static int first296(int id, int expected) {\n'
                    '    assert(id == expected); ++broadcasts296; return id;\n}')
    print(f'PASS  {arm} {len(guards) + 7*coded + len(extra)} fallbacks and reversal', file=sys.stderr)
    return support, body


def prepare(work, repo, cxx, stop=False, down=None):
    label = 'stop272' if stop else 'pick271'
    flags = (*FLAGS[:-1], 'DS4_TEST_' + label.upper())
    src, changed, preprocess = patched(work, repo, cxx, HERE / f'maya-{label}.patch')
    start = '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && ' + flags[-1]
    restored = changed
    require(changed.count(start) == (4 if stop else 1), 'unexpected guards')
    while start in restored:
        addition = part(restored, start, '#endif\n') + '#endif\n'
        fallback = addition.partition('#else\n')[2].removesuffix('#endif\n')
        restored = restored.replace(addition, fallback, 1)
    require(restored == src, 'unexpected edit')
    before, after = [kernel(code, 'down_kernel') for code in (src, changed)]
    controls = [(*flags[:-1], flags[-1] + '=' + n) for n in ('0', '2')]
    controls.append((*flags[:2], '__gfx908__', flags[-1]))
    controls.extend(tuple(f for f in flags if f != omit) for omit in flags)
    for opts in controls:
        require(preprocess(before, opts).split() == preprocess(after, opts).split(), 'different fallback')
    original = preprocess(before, ())
    active = preprocess(after, flags)
    support = ''
    if down:
        require(stop, 'staged down requires the stop272 control')
        support, active = staged(work, repo, cxx, changed, flags, down)
    pick = 'odd ? bd[i] : ad[i]'
    require(active.count(pick) == 1 and pick not in original, 'missing accumulator selection')
    if stop:
        condition = part(active, 'constexpr bool stop_here = ', ';').partition(' = ')[2]
        require(active.count('if (i == ne) break;') == 2 and
                active.count('i == 0 ? first : es[i]') == 2, 'missing suffix exit')
        require('return type == kQ8_0 || type == kIQ4_NL ? 32 : 256;' in (work/'ds4_iq.cuh').read_text() and
                'if (a.n_ff % block_values(a.td) != 0' in part(src, 'bool down(const Args& a,', '\n}'),
                'whole-block dispatch')
    else:
        condition = '(' + part(active, 'if constexpr (PAIR && RP == 1', ') {').partition('(')[2] + ')'
    # Count the actual calls to the candidate branch. This also distinguishes
    # a disabled build from two matching control executions.
    active = active.replace('const float sum = fma_no_contract(', '++selected; const float sum = fma_no_contract(')
    require(active.count('++selected;') == 1, 'selection instrumentation')
    bad = (active.replace('i == 0 ? first : es[i]', 'i <= 1 ? first : es[i]', 1) if stop else
           active.replace(pick, 'odd ? ad[i] : bd[i]'))
    if down:
        # Change only a pointer in the tested projections. The IQ2_XXS
        # path still exercises its original stop272 negative control.
        bad = bad.replace('rows293[i].q', 'rows293[0].q')
        require(bad.count('rows293[0].q') == 1, 'missing staged input mutation')
    common = slices(src, (work/'ds4_iq.cuh').read_text(), (work/'ggml-common.h').read_text())
    prefix = common[:common.index('template <int T, int NE,')]
    shim = (HERE / 'maya_ne143_math.cpp').read_text().partition('constexpr int embd =')[0]
    require(shim.count('#include "kernels.inc"') == 1, 'serial lane harness')
    (work / 'serial.inc').write_text(shim)
    (work / 'kernels.inc').write_text('\n'.join((
        prefix, support, 'static size_t selected;', f'constexpr bool stop272 = {str(stop).lower()};',
        'constexpr bool enabled(int T, int NE, int RP, bool AH, int RW, bool PS, bool PAIR) {',
        'return ' + condition + '; }',
        'namespace control {', original, '}', 'namespace trial {', active, '}',
        'namespace mutant {', bad, '}',
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stop272', action='store_true')
    for arm in ('down293-8k', 'down293', 'code294', 'grid296'):
        mode.add_argument('--'+arm, action='store_const', dest='down', const=arm)
    args = parser.parse_args()
    label = args.down or ('stop272' if args.stop272 else 'pick271')
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix=f'maya-{label}-') as name:
        work = Path(name).resolve()
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', GIT_CEILING_DIRECTORIES=str(work.parent),
                          TMPDIR=name, CLANG_MODULE_CACHE_PATH=str(work/'cache'))
        cxx = shlex.split(os.environ.get('CXX', 'c++'))
        prepare(work, args.maya.resolve(), cxx, args.stop272 or bool(args.down), args.down)
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if args.down:
            flags.append('-DTEST_DOWN293=1')
        if args.down in ('code294', 'grid296'):
            flags += ['-DTEST_CODE294=1', '-I', HERE]
        if args.down == 'grid296':
            flags.append('-DTEST_GRID296=1')
        if args.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        exe = work / 'cpu'
        sp.run([*cxx, *flags, '-I', work, HERE / 'maya_pick271_math.cpp', '-o', exe], cwd=work, check=True)
        sp.run([exe], cwd=work, check=True)
    print(f'PASS  {label} and patch reversal')


if __name__ == '__main__':
    main()
