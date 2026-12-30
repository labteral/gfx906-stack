#!/usr/bin/env python3
"""Compare the pinned and patched gate/up kernels by serial CPU wave64 simulation.

Use --maya /path/to/local/git [--sanitize] [--perm255 | --perm292-fill | --perm292].
The patch is applied only in a
temporary export. Check the actual device preprocessor branch with host Clang
or GCC. No selector, device compiler, occupancy, hardware memory model, shuffle
tree, activation epilogue or timing is tested. The NE143 host arithmetic shims
model signed dp4a, finite half conversion and explicit FP32 rounding.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ne143_math import FILES, HERE, PIN, blob, function, part, require, slices

PATCH = HERE / 'maya-lane145.patch'
SOURCE = 'src/ds4/ds4_iq.cu'
FLAGS = ('MAYA_USE_HIP', 'MAYA_HIP_WAVE64', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_LANE145')


def gate(src):
    pos = src.index('__global__ void __launch_bounds__(kThreads) gate_up_kernel(')
    start = src.rindex('template <int T, int NE,', 0, pos)
    return function(src[start:], 'template <int T, int NE,')


def support(work, src):
    # Reuse NE143's CPU intrinsics and selected decode branches, excluding
    # its serial kernels. Here all 256 threads really contribute to the table.
    shim = (HERE / 'maya_ne143_math.cpp').read_text().partition('static Bits trace;')[0]
    common = slices(src, (work / 'ds4_iq.cuh').read_text(), (work / 'ggml-common.h').read_text())
    prefix = common[:common.index('template <int T, int NE,')]
    (work / 'shim.inc').write_text(shim)
    (work / 'math.inc').write_text('\n'.join([
        prefix,
        function(src, 'template <int T>\n__device__ __forceinline__ void load_tab('),
        part(src, 'template <int T, bool CT>   // (the words', '// the groups a token'),
    ]))


def instrument(body):
    # Scheduling points are C++ awaitables defined by the harness. Observe
    # entry reads and the identifiers passed to the unchanged row loop.
    for old, new in [
        ('void __launch_bounds__(kThreads) gate_up_kernel', 'Lane gate_up_kernel'),
        ('__shared__ int es[NE], xr[NE];', '__shared__ int es[NE], xr[NE]; bind_shared(es, xr);'),
        ('if (!loaded) {', 'if (!loaded) { begin_load(tab, sizeof(tab) / sizeof(*tab));'),
        ('for (int p = 0; p < RP; ++p)', 'check_ids(grp, bx, mm, ne, es, xr); for (int p = 0; p < RP; ++p)'),
    ]:
        require(body.count(old) == 1, 'unexpected kernel marker ' + old)
        body = body.replace(old, new)
    require('a.grp_ent[' in body, 'missing grouped reads')
    return body.replace('a.grp_ent[', 'Entries{a.grp_ent}[')


def permutation(work, src, changed, preprocess):
    """Keep the original table load, row loop, reductions and epilogue."""
    before, after = gate(src), gate(changed)
    helper = part(changed, '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && DS4_TEST_PERM255',
                  "// CT: IQ1_M's codes")
    require(changed.replace(helper, '').replace(after, before) == src, 'unexpected edit outside decoder')
    start, end = 'Sub sg, su;', '#pragma unroll\n                    for (int i = 0; i < NE; ++i)'
    require(before.replace(part(before, start, end), part(after, start, end)) == after, 'accumulation changed')
    flags = ('MAYA_USE_HIP', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_PERM255')
    off = (*flags[:-1], 'DS4_TEST_PERM255=0')
    guards = [off, (*flags[:-1], 'DS4_TEST_PERM255=2'), (*flags[:2], '__gfx908__', flags[-1])]
    guards += [tuple(f for f in flags if f != omit) for omit in flags]
    for opts in guards:
        clean = preprocess(before, opts)
        guarded = preprocess(helper + after, opts)
        # A redundant scope around the two fallback calls is the only change.
        fallback = part(clean, 'pg.get(', '#pragma unroll').strip()
        require(''.join(guarded.split()) == ''.join(clean.replace(fallback, '{' + fallback + '}').split()),
                'fallback changed ' + str(opts))
    decode = preprocess(helper, flags)
    require(decode.count('__builtin_amdgcn_perm(') == 2, 'permutation calls')
    (work / 'decode255.inc').write_text(decode)
    with (work / 'gate.inc').open('w') as f:
        for name, body, defs in [('original', before, off), ('patched', after, flags), ('disabled', after, off)]:
            f.write('namespace ' + name + ' {\n' + instrument(preprocess(body, defs)) + '}\n')
    print(f'PASS  {len(guards)} perm255 fallbacks and patch reversal', file=sys.stderr)


def patched(work, repo, cxx, patch, *extra):
    """Export the pinned IQ sources and undo the patch before host simulation."""
    for path, digest in FILES.items():
        raw = blob(repo, path)
        require(hashlib.sha256(raw).hexdigest() == digest, f'unexpected {path} at {PIN}')
        dest = work / (path if path == SOURCE else Path(path).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    target = work / SOURCE
    src = target.read_text()
    support(work, src)
    patches = [p.read_bytes() for p in (patch, *extra)]
    apply = ['git', 'apply', '--no-index', '--whitespace=error']
    for data in patches:
        sp.run(apply, cwd=work, input=data, check=True)
    changed = target.read_text()
    for data in reversed(patches):
        sp.run([*apply, '-R'], cwd=work, input=data, check=True)
    require(target.read_text() == src, 'patch did not round-trip')

    def preprocess(text, definitions):
        flags = ['-D' + flag for flag in definitions]
        out = sp.check_output([*cxx, '-std=c++20', '-E', '-P', '-x', 'c++', *flags, '-'],
                              cwd=work, text=True, input=text)
        return out.strip() + '\n'

    return src, changed, preprocess


def selectors(work, repo, cxx, series, control, flags, preprocess, wide, coded, cap):
    patches = (*series, HERE / 'maya-addr276.patch', HERE / 'maya-perm292.patch')
    _, trial, _ = patched(work, repo, cxx, *patches)
    start = '#if defined(MAYA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && DS4_TEST_PERM255'
    if coded:
        require(not wide, 'pair codes require the packed table')
        (work / 'maya-code294.cuh').write_bytes((HERE / 'maya-code294.cuh').read_bytes())
        _, changed, _ = patched(work, repo, cxx, *patches, HERE / 'maya-gate295.patch')
        before, after = (part(src, start, "// CT: IQ1_M's codes") + gate(src) for src in (trial, changed))
        macro = 'DS4_TEST_GATE295'
        for layout in ('DS4_TEST_FILL292', 'DS4_TEST_PERM292'):
            for value in (None, '0', '2', '1'):
                if layout == 'DS4_TEST_FILL292' and value == '1':
                    continue
                opts = (*flags, layout) + ((macro+'='+value,) if value is not None else ())
                require(preprocess(before, opts).split() == preprocess(after, opts).split(), 'different table fallback')
        trial = changed
        flags = (*flags, macro)
    old, new = (part(src, start, "// CT: IQ1_M's codes") for src in (control, trial))
    require(trial.replace(new, old).replace(gate(trial), gate(control)) == control, 'selector scope')
    knob = 'DS4_TEST_PERM292' if wide else 'DS4_TEST_FILL292'
    active = (*flags, knob)
    guards = [(*flags, knob+'=0'), (*flags, knob+'=2'),
              tuple('__gfx908__' if x == '__gfx906__' else x for x in active)]
    guards += [tuple(x for x in active if x != omit) for omit in active if omit != 'DS4_TEST_GATE295']
    guard = ('\n#if defined(DS4_IQ_SELECTORS292) || defined(DS4_IQ_FILL292) || defined(DS4_Q8_ROWS276) || '
             'defined(DS4_IQ_GATE295)\n#error macro leaked\n#endif')
    for opts in guards:
        require(preprocess(new + gate(trial) + guard, opts).split() ==
                preprocess(old + gate(control), opts).split(), 'different selector fallback ' + str(opts))
    text = preprocess(new + gate(trial) + guard, active)
    if cap:
        require(coded, 'cap297 requires gate295')
        _, candidate, _ = patched(work, repo, cxx, *patches, HERE / 'maya-gate295.patch',
                                  HERE / 'maya-cap297.patch')
        require(candidate.replace(gate(candidate), gate(trial)) == trial, 'cap297 scope')
        guard += '\n#ifdef DS4_IQ_CAP297\n#error macro leaked\n#endif'
        toggle = 'DS4_TEST_CAP297'
        options = [active, (*active, toggle+'=0'), (*active, toggle+'=2'),
                   (*flags, 'DS4_TEST_PERM292', toggle), (*flags[:-1], knob, toggle)]
        options.extend((*defs, toggle) for defs in guards)
        for opts in options:
            require(preprocess(new + gate(candidate) + guard, opts).split() ==
                    preprocess(new + gate(trial) + guard, opts).split(), 'different cap297 fallback ' + str(opts))
        text = preprocess(new + gate(candidate) + guard, (*active, toggle))
        lo = text.index('void __launch_bounds__(kThreads,')
        hi = text.index('gate_up_kernel(', lo)
        require(' '.join(text[lo:hi].split()) == 'void __launch_bounds__(kThreads, (T == kIQ1_S && PS && '
                '!PAIR && !AH && RP == 1 && RW == 1 && EPI == 0 && NE == 4) ? 4 : 1)', 'launch bounds')
        text = text[:lo] + 'void __launch_bounds__(kThreads) ' + text[hi:]
        eager = 'if ((int) blockIdx.x < items) iq1s_table292(tab);'
        require(text.count(eager) == 1, 'cap297 load marker')
        text = text.replace(eager, 'if ((int) blockIdx.x < items) { begin_load(tab, sizeof(tab) / '
                            'sizeof(*tab)); iq1s_table292(tab); }')
        print(f'PASS  {len(options)} cap297 fallbacks and patch reversal', file=sys.stderr)
    decode, marker, kernel = text.partition('template <int T, int NE,')
    require(marker and decode.count('__builtin_amdgcn_perm(') == 2+2*wide+4*coded and
            kernel.count('iq1s_perm292(') == 2*wide and kernel.count('decode294(') == 2*coded and
            kernel.count('if constexpr (step273) iq1s_table292(tab);') == 1, 'selector dispatch')
    read = 'const uint32_t g = iq1s_grid_gpu[j];'
    require(decode.count(read) == 1, 'grid read marker')
    (work / 'decode255.inc').write_text(decode.replace(read, 'record292(j); ' + read))
    print(f'PASS  {len(guards)+7*coded} {macro if coded else knob} fallbacks and patch reversal', file=sys.stderr)
    return marker + kernel


def early_exit(work, repo, cxx, perm, addresses=False, wide=False, fill=False, coded=False, cap=False):
    decoder = HERE / 'maya-perm255.patch'
    series = [decoder] if perm else []
    series.append(HERE / 'maya-step273.patch')
    src, changed, preprocess = patched(work, repo, cxx, *series)
    flags = ('MAYA_USE_HIP', '__HIP_DEVICE_COMPILE__', '__gfx906__', 'DS4_TEST_STEP273')
    if perm:
        # Check the matching control with only the decoder enabled. Also
        # exercise its seven fallbacks and export its exact byte selectors.
        original, control, _ = patched(work, repo, cxx, decoder)
        require(src == original, 'different upstream')
        permutation(work, original, control, preprocess)
        base = ('DS4_TEST_PERM255',)
    else:
        control, base = src, ()
    before, after = gate(control), gate(changed)
    require(changed.replace(after, before) == control, 'unexpected edit outside gate/up')
    off = (*flags[:-1], 'DS4_TEST_STEP273=0')
    guards = [off, (*flags[:-1], 'DS4_TEST_STEP273=2'), (*flags[:2], '__gfx908__', flags[-1])]
    guards += [tuple(f for f in flags if f != omit) for omit in flags]
    for opts in guards:
        options = (*base, *opts)
        require(preprocess(before, options).split() == preprocess(after, options).split(),
                'different gate fallback')
    active = preprocess(after, (*base, *flags))
    if addresses:
        _, prepared, _ = patched(work, repo, cxx, *series, HERE / 'maya-addr276.patch')
        body = gate(prepared)
        require(prepared.replace(body, after) == changed, 'address setup scope')
        knob = 'DS4_TEST_ADDR276'
        extra = [(), (knob+'=0',), (knob+'=2',)]
        for values in extra:
            require(preprocess(body, (*base, *flags, *values)).split() == active.split(), 'address fallback')
        for opts in guards:
            require(preprocess(body, (*base, *opts, knob)).split() == preprocess(before, (*base, *opts)).split(),
                    'active addresses on another target')
        active = preprocess(body + '\n#ifdef DS4_Q8_ROWS276\n#error rows macro leaked\n#endif',
                            (*base, *flags, knob))
        if wide or fill:
            active = selectors(work, repo, cxx, series, prepared, (*base, *flags, knob), preprocess, wide, coded, cap)
        store = 'rows276[threadIdx.x].d ='
        rows = 'for (int p = 0; p < RP; ++p)'
        require(active.count(store) == active.count(rows) == 1, 'address markers')
        active = active.replace(store, '++writes276; ' + store)
        active = active.replace(rows, 'if constexpr (step273) check276(a, ne, rows276); ' + rows)
        print(f'PASS  {len(guards)+len(extra)} addr276 fallbacks and patch reversal', file=sys.stderr)
    condition = part(active, 'constexpr bool step273 =', ';')
    test = 'if (step273 && i == ne) break;'
    require(active.count(test) == active.count('else if (step273 || i < ne)') == 2, 'missing exits')
    active = active.replace(test, 'if (step273 && (++seen273, i == ne)) { ++exits273; break; }')
    generated = ['template<int T, int NE, bool PS, int EPI=0, bool PAIR=false, int RW=1, int RP=1, bool AH=false>',
                 'constexpr bool selected() { ' + condition + '; return step273; }']
    for name, body in [('original', preprocess(gate(src), ())), ('patched', active),
                       ('disabled', preprocess(after, off))]:
        generated.append('namespace ' + name + ' {\n' + instrument(body) + '}\n')
    (work / 'gate.inc').write_text('\n'.join(generated))
    print(f'PASS  {len(guards)} step273 fallbacks and patch reversal', file=sys.stderr)


def prepare(work, repo, cxx, perm=False, step=False, addresses=False, wide=False, fill=False, coded=False, cap=False):
    if wide or fill:
        return early_exit(work, repo, cxx, True, True, wide, fill, coded, cap)
    if step or addresses:
        return early_exit(work, repo, cxx, perm, addresses)
    src, changed, preprocess = patched(work, repo, cxx, HERE / 'maya-perm255.patch' if perm else PATCH)
    if perm:
        return permutation(work, src, changed, preprocess)
    before, after = gate(src), gate(changed)
    require(src.replace(before, after) == changed, 'patch changed more than gate_up_kernel')
    loop = 'for (int p = 0; p < RP; ++p)'
    require(before[before.index(loop):] == after[after.index(loop):], 'row arithmetic changed')
    # Compare before any host instrumentation. Outside this kernel the source
    # is byte-identical. Also check the guarded macro cannot leak past it.
    guarded = after + '\n#ifdef DS4_WAVE_IDS_145\n#error lane145 guard leaked\n#endif\n'
    active = preprocess(guarded, FLAGS)
    disabled = (*FLAGS[:-1], 'DS4_TEST_LANE145=0')
    original = preprocess(before, disabled)
    off = preprocess(guarded, disabled)
    intrinsic = '__builtin_amdgcn_readlane'
    require(active.count(intrinsic) == 1 and intrinsic not in off, 'wrong readlane branch')
    guards = [disabled, (*FLAGS[:-1], 'DS4_TEST_LANE145=2'), (*disabled, 'DS4_IQ_STRICT_FP=1')]
    guards += [tuple(f for f in FLAGS if f != omit) for omit in FLAGS]
    for flags in guards:
        expected = preprocess(before, flags)
        actual = preprocess(guarded, flags)
        require(''.join(actual.split()) == ''.join(expected.split()), f'off differs from upstream for {flags}')
    # Check the actual constexpr predicate even for types not emulated here.
    predicate = part(active, 'constexpr bool wave_ids =', ';')
    generated = ['template<int T, int NE, bool PS, int EPI=0, bool PAIR=false, int RW=1>',
                 'constexpr bool selected() { ' + predicate + '; return wave_ids; }']
    for name, body in [('original', original), ('patched', active), ('disabled', off)]:
        generated.append('namespace ' + name + ' {\n' + instrument(body) + '}\n')
    (work / 'gate.inc').write_text('\n'.join(generated))
    print(f'Maya {PIN}, patch sha256={hashlib.sha256(PATCH.read_bytes()).hexdigest()}, '
          f'{len(guards)} preprocessed fallbacks match upstream ignoring whitespace', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path, help='local Maya Git repository')
    parser.add_argument('--sanitize', action='store_true', help='enable ASan and UBSan')
    parser.add_argument('--perm255', action='store_true', help='exercise the byte permutation decoder')
    parser.add_argument('--step273', action='store_true', help='stop at the active count, optionally with --perm255')
    parser.add_argument('--addr276', action='store_true', help='prepare row addresses with the early exit')
    table = parser.add_mutually_exclusive_group()
    table.add_argument('--perm292-fill', action='store_true', help='fill the packed grid four entries at a time')
    table.add_argument('--perm292', action='store_true', help='include perm255, step273, addr276 and paired selectors')
    table.add_argument('--gate295', action='store_true', help='encode two ternary values per selector byte')
    table.add_argument('--cap297', action='store_true', help='stage the gate295 table before the four-slot loop')
    opt = parser.parse_args()
    if opt.cap297:
        opt.gate295 = True
    if opt.gate295:
        opt.perm292_fill = True
    if opt.perm292 or opt.perm292_fill:
        opt.perm255 = opt.addr276 = True
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-lane145-') as directory:
        work = Path(directory).resolve()
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', GIT_CEILING_DIRECTORIES=str(work.parent),
                          TMPDIR=str(work), CLANG_MODULE_CACHE_PATH=str(work / 'cache'))
        cxx = shlex.split(os.environ.get('CXX', 'c++'))
        prepare(work, opt.maya.resolve(), cxx, opt.perm255, opt.step273, opt.addr276, opt.perm292,
                opt.perm292_fill, opt.gate295, opt.cap297)
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if opt.perm255:
            flags.append('-DTEST_PERM255=1')
        if opt.step273 or opt.addr276:
            flags.append('-DTEST_STEP273=1')
        if opt.addr276:
            flags.append('-DTEST_ADDR276=1')
        if opt.perm292 or opt.perm292_fill:
            flags.append('-DTEST_FILL292=1')
        if opt.perm292:
            flags.append('-DTEST_PERM292=1')
        if opt.gate295:
            flags.append('-DTEST_GATE295=1')
        if opt.cap297:
            flags.append('-DTEST_CAP297=1')
        if opt.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        sp.run([*cxx, *flags, '-I', work, HERE / 'maya_lane145_math.cpp', '-o', 'cpu'], check=True, cwd=work)
        sp.run([work / 'cpu'], check=True, cwd=work)


if __name__ == '__main__':
    main()
