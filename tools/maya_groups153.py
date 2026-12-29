#!/usr/bin/env python3
"""Check IQ2_XXS paired down schedules, on the host and optionally in linked HIP images."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, require
from maya_cpu_offline import DATA, public_tree
from maya_hip_build import headers, hip_flags
from maya_lane145 import tool_chain
import maya_ne143 as iq

PATCH = HERE / 'maya-groups153.patch'
FLAG = 'DS4_TEST_GROUPS153'
OUT = DATA / 'maya-groups153.csv'
CAP = (4, 5, 6, 8)


def dynamic(patched):
    """Reconstruct the first schedule before the fixed-shape guard."""
    start = patched.index('#if defined(MAYA_USE_HIP) && defined(DS4_TEST_GROUPS153)')
    stop = patched.index('#endif\n', start) + len('#endif\n')
    return patched[:start] + patched[stop:]


def prepare(tmp, opt):
    env, cc, tool = tool_chain(opt, tmp)
    _, ds = public_tree(tmp, opt.maya, env, bool(opt.inputs))
    project = ds.parent.parent
    source = ds / 'ds4_iq.cu'
    original = source.read_bytes()
    require(hashlib.sha256(original).hexdigest() == iq.FILES[source.name], 'unexpected IQ file')

    def apply(*args):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *args, PATCH],
               cwd=project, check=True, env=env)

    apply()
    patched = source.read_bytes()
    apply('-R')
    require(source.read_bytes() == original, 'reversal failed')
    if opt.inputs:
        require(opt.inputs.is_dir(), 'use a local input directory')
        hip, _ = hip_flags(cc, headers(tmp, opt.inputs, env), iq.ARCH)
        print(tool(cc.name, '--version').splitlines()[0], file=sys.stderr)

        def build(label, *flags):
            out = tmp / (label + '.o')
            print('Compiling ' + label, file=sys.stderr, flush=True)
            sp.run([*hip, *flags, '-cuid=maya_iq_probe', '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                    '-c', 'src/ds4/ds4_iq.cu', '-o', out], cwd=project, check=True, env=env)
            return out

        control = build('control')
        source.write_text(dynamic(patched.decode()))
        build('dynamic', '-D' + FLAG + '=1')
        source.write_bytes(patched)
        build('fixed', '-D' + FLAG + '=1')
        disabled = build('disabled')
        require(control.read_bytes() == disabled.read_bytes(), 'disabled object changed')
        print('PASS  disabled object identical', file=sys.stderr)
    return env, tool, original.decode(), patched.decode()


def shape(name):
    m = re.fullmatch(r'_ZN4maya3ds44gguf2iq12_GLOBAL__N_111down_kernelI'
                     r'Li16ELi([4568])ELi1ELb0ELi4ELb([01])ELb1EEEvNS2_4ArgsEi', name)
    if m:
        return 'down', 'IQ2_XXS', 1, 0, 4, int(m[2]), 1, int(m[1])


def inspect(tmp, tool):
    def read(label):
        test = label != 'control'
        return iq.inspect(tool, tmp / (label + '.o'), test, selector=shape,
                          expected=8 if test else 4, switches=(FLAG,))

    def names(label):
        return set(re.findall(r'^\w+ T (\w+)$', tool('llvm-nm', tmp / (label + '.co')), re.M))

    ref = read('control')
    base = names('control')
    require(len(base) == 1445 and all(not shape(k) or shape(k)[5] == 0 for k in base), 'control coverage')
    rows = [dict(schedule='full', **r) for r in ref]
    for label in ('dynamic', 'fixed'):
        merged = read(label)
        added = names(label) - base
        require(len(added) == 4 and base <= names(label) and
                all(shape(k) and shape(k)[5] == 1 for k in added), 'unexpected kernel change')
        require([r for r in merged if not r['persistent']] == ref, 'full-grid kernel changed')
        rows.extend(dict(schedule=label, **r) for r in merged if r['persistent'])
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def selectors(tmp, env, original, patched):
    begin = 'template <int T, int NE>\nvoid launch_dn('
    end = '// (a window of 5 or 6 tokens:'
    def dispatch(text):
        return text[text.index(begin):text.index(end)]

    ref = dispatch(original)
    test = dispatch(patched)
    require(dynamic(patched).replace(test, ref) == original, 'unrelated source edits')
    guard = test.index('#if DS4_IQ_PERSIST_BUILD && defined(MAYA_USE_HIP)')
    require(test[:guard] + test[test.index('#endif\n', guard) + 7:] == ref, 'different fallback')
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    fixed = ['-DDS4_IQ_PERSIST_BUILD=1', '-DMAYA_USE_HIP=1', '-DMAYA_HIP_WAVE64=1']
    opts = [*fixed, '-DMAYA_HIP_ARCHS="gfx906"', '-D' + FLAG + '=1']

    def cpp(src, defines):
        return sp.check_output([*cxx, '-std=c++20', '-x', 'c++', '-E', '-P', *defines, '-'],
                               env=env, cwd=tmp, text=True, input=src)

    for i in range(len(opts)):
        flags = opts[:i] + opts[i+1:]
        require(cpp(test, flags).split() == cpp(ref, flags).split(), 'disabled flag changed dispatch')
    with (tmp / 'selectors.inc').open('w') as f:
        for name, body, flags in [('control', ref, fixed), ('trial', test, opts),
                                  ('other', test, fixed + ['-DMAYA_HIP_ARCHS="gfx906,gfx908"', opts[-1]])]:
            f.write('namespace ' + name + ' {\n' + cpp(body, flags) + '}\n')
    sp.run([*cxx, '-std=c++20', '-O2', '-I', tmp, '-I', tmp / 'maya/src/ds4',
            HERE / 'maya_groups153.cpp', '-o', 'cpu'], check=True, env=env, cwd=tmp)
    for value in (None, '', '0', '01', '11', '-1', '1'):
        active = value == '1'
        result = sp.run([tmp / 'cpu', *(['active'] if active else [])], cwd=tmp, check=True,
                        env=env if value is None else {**env, FLAG: value}, capture_output=True, text=True)
        require(result.stdout == f'35840 {56 if active else 0}\n', 'host dispatch counts')
        events = re.findall(r'^maya ds4 groups153 selected capacity=(\d+) blocks=240 full=1920$', result.stderr, re.M)
        require(tuple(map(int, events)) == (CAP if active else ()), 'selection markers')
    print('PASS  250,880 selector cases, 56 eligible trials, mixed-target and occupancy fallbacks', file=sys.stderr)


def check(data):
    rows = list(csv.DictReader(io.StringIO(data)))
    require([(r['schedule'], int(r['capacity'])) for r in rows] ==
            [(s, k) for s in ('full', 'dynamic', 'fixed') for k in CAP], 'schedule coverage')
    for r in rows:
        k = int(r['capacity'])
        require((r['projection'], r['format']) == ('down', 'IQ2_XXS') and
                [int(r[key]) for key in ('rp', 'ahead', 'rw', 'persistent', 'pair')] ==
                [1, 0, 4, int(r['schedule'] != 'full'), 1], 'wrong kernel shape')
        require(int(r['dot4']) == 8*k and int(r['group_segment_fixed_size']) == 2048 + 4*k and
                all(int(r[key]) == 0 for key in ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size')),
                'unexpected dot, LDS or spill count')
        require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest format')
    for base, dynamic_row, fixed in zip(rows[:4], rows[4:8], rows[8:]):
        require(int(fixed['waits']) + 1 == int(base['waits']) < int(dynamic_row['waits']) and
                int(fixed['code_bytes']) < int(base['code_bytes']) < int(dynamic_row['code_bytes']) and
                int(base['vgpr_count']) < int(fixed['vgpr_count']) <= int(dynamic_row['vgpr_count']) and
                int(base['sgpr_count']) + 14 == int(fixed['sgpr_count']) == int(dynamic_row['sgpr_count']) - 12,
                'update register and code comparisons for this toolchain')
    print('PASS  12 paired IQ2_XXS entries, full, dynamic and fixed schedules', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path, help='local pinned repository for the CPU selector tests')
    parser.add_argument('--inputs', type=Path, help='add HIP compilation from local inputs')
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    if not opt.maya:
        if opt.inputs:
            parser.error('specify --maya with --inputs')
        check(OUT.read_text())
        return
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-groups153-') as name:
        tmp = Path(name).resolve()
        env, tool, original, patched = prepare(tmp, opt)
        selectors(tmp, env, original, patched)
        if opt.inputs:
            data = inspect(tmp, tool)
            check(data)
            sys.stdout.write(data)


if __name__ == '__main__':
    main()
