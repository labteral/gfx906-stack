#!/usr/bin/env python3
"""Compare expanding the eight IQ1_S scales at setup with the paired 70-byte reader."""
import argparse
import csv
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_duo290 as duo
from maya_prepare import TRIALS, digest, inventory, overlay, patch, require

HERE = Path(__file__).resolve().parent
DATA = duo.DATA.with_name('maya-scales303.csv')
PATCH = 'maya-scales303.patch'
ARMS = {70: 'duo290', 74: 'signed8', 76: 'signed8-fp32'}


def compare(build, versions, clang, env):
    exe = Path(shutil.which(str(clang)) or clang).absolute().with_name('llvm-mca')
    return [duo.measure(build, name, versions[size], exe, env, size-64) for size, name in ARMS.items()]


def clang_reader(tmp, args):
    """Build just the CPU translation unit. Never use a 70-byte plan with larger records."""
    args.isolated = True
    cc, env = duo.linux.seed(tmp, args)
    clean = inventory(tmp/'maya')
    overlay(tmp, TRIALS['duo290'])
    base = duo.reader.compile_reader(tmp, cc, env, 'duo290')
    patch(tmp, PATCH)
    require(duo.reader.compile_reader(tmp, cc, env, 'duo290') == base, 'disabled Clang build changed')
    unit = tmp / 'maya/src/ds4/ds4_iq_cpu.cpp'
    original = unit.read_text()
    include = '#include "maya_tile236.hpp"'
    check = 'sizeof(planes232::Codes)+sizeof(planes232::Meta)==70'
    require(original.count(include) == original.count(check) == 1, 'unexpected CPU wrapper')
    versions = {70: base[0]}
    for size in (74, 76):
        unit.write_text(original.replace(include, f'#define DS4_TEST_SCALES303 {size}\n' + include)
                        .replace(check, check[:-2] + str(size)))
        versions[size], _ = duo.reader.compile_reader(tmp, cc, env, 'duo290')
    unit.write_text(original)
    patch(tmp, PATCH, reverse=True)
    overlay(tmp, TRIALS['duo290'], reverse=True)
    require(inventory(tmp/'maya') == clean, 'Linux source did not reverse')
    return compare(duo.BUILDS[0], versions, cc, env)


def fixture(tmp, args):
    def run(cmd):
        return sp.run(cmd, check=True, stdout=sp.PIPE, cwd=tmp, timeout=180)

    duo.single.prepare(args.maya.resolve(), tmp, run)
    flags = ['-std=c++20', '-fno-fast-math', '-ffp-contract=off', *duo.single.add_planes(tmp, 'tile236'),
             '-DMAYA_PLANES_CHECK', '-DDS4_TEST_READ286=1', '-DDS4_TEST_DUO290=1']
    opts = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
            '-fno-omit-frame-pointer'] if args.sanitize else ['-O2']
    apply = ['git', 'apply', '-p3', '--no-index', '--whitespace=error']
    header = tmp / 'maya_tile236.hpp'
    original = digest(header)
    changes = [HERE/name for name in ('maya-read286.patch', 'maya-duo290.patch', PATCH)]
    for p in changes[:2]:
        run([*apply, p])

    def build(attr, size):
        mode = [] if size == 70 else [f'-DDS4_TEST_SCALES303={size}']
        run([args.gcc, *flags, *mode, '-O3', *([] if attr else ['-march=broadwell']),
             '-S', 'maya_iq1_single.cpp', '-o', 'reader.s'])
        return (tmp/'reader.s').read_text()

    originals = [build(v, 70) for v in (False, True)] if args.gcc else []
    run([*apply, changes[2]])
    x86 = platform.machine().lower() in ('x86_64', 'amd64')
    require(x86 or not args.native, 'native x86-64 required')
    for size in (74, 76):
        for mode in (['emulated', 'native'] if x86 else ['emulated']):
            run([*shlex.split(os.environ.get('CXX', 'c++')), *flags, *opts, '-DDS4_TEST_BUILD242=1',
                 f'-DDS4_TEST_SCALES303={size}',
                 *(['-DMAYA_EMULATE'] if mode=='emulated' else []), 'maya_iq1_single.cpp', '-o', 'check'])
            test = sp.run(['./check'], stdout=sp.PIPE, cwd=tmp, timeout=180)
            if mode=='native' and test.returncode==77 and not args.native:
                continue
            test.check_returncode()
            require(test.stdout==duo.single.DATA.read_bytes(), 'wrong paired outputs')
            print(f'PASS  {mode} {size} bytes, both encoders, 63488 finite factors, full rows, odd tails and guards',
                  file=sys.stderr)
    results = []
    for attr, base in enumerate(originals):
        versions = {n: build(bool(attr), n) for n in ARMS}
        require(versions[70] == base, 'disabled GCC assembly changed')
        results.extend(compare(duo.BUILDS[1+attr], versions, args.clang, os.environ))
    for p in reversed(changes):
        run([*apply, '-R', p])
    require(digest(header) == original, 'fixture reversal failed')
    return results


def audit(rows):
    require([(r['build'],r['arm']) for r in rows] == [(b,a) for b in duo.BUILDS for a in ARMS.values()],
            'missing or duplicated scale variants')
    control = duo.load()
    duo.audit(control)
    require(rows[::3] == control[1::2], 'paired control changed')
    for row in rows:
        require(re.fullmatch('[0-9a-f]{64}', row['loop_sha256']), 'invalid loop hash')
        require(row['rows'] == 2 and row['cycles9'] == row['ordered9'] and row['cycles20'] == row['ordered20']
                and row['stores'] == 0 and 0 < row['loads'] < row['insns'] <= row['uops']
                and 0 < row['cycles9'] < row['cycles20'], 'unexpected paired assembly')
    for offset in range(0, len(rows), 3):
        require(len({r['loop_sha256'] for r in rows[offset:offset+3]}) == 3, 'identical loops')


def load():
    with DATA.open() as f:
        data = csv.DictReader(f)
        require(tuple(data.fieldnames or ()) == duo.FIELDS, 'wrong scale columns')
        return [{k:int(v) if k in duo.FIELDS[2:-1] else v for k,v in row.items()} for row in data]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ('maya', 'llama', 'inputs', 'link-inputs'):
        parser.add_argument('--'+k, type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--gcc', help='MinGW x86-64 compiler, enables both cross-builds')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--native', action='store_true', help='require native x86-64 AVX2, FMA and F16C')
    args = parser.parse_args()
    require(bool(args.gcc) == all((args.llama, args.inputs)) and
            (args.gcc or not any((args.llama, args.inputs, args.link_inputs))),
            'supply --gcc, --llama and --inputs together')
    if not args.maya:
        require(not (args.gcc or args.sanitize or args.native), 'provide --maya')
        audit(load())
        print('PASS  paired 70 / 74 / 76-byte CPU scale comparisons')
        return
    with tempfile.TemporaryDirectory() as name:
        gcc = fixture(Path(name).resolve(), args)
    if args.gcc:
        with tempfile.TemporaryDirectory() as name:
            rows = clang_reader(Path(name).resolve(), args) + gcc
        audit(rows)
        duo.write(rows)


if __name__ == '__main__':
    main()
