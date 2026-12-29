#!/usr/bin/env python3
"""Exercise the real serial Maya round, #142 and the opt-in width timing patch on a host."""
import argparse
from collections import Counter
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_origin147 import LLAMA, MAIN, SUFFIX, TOOLS, build_env, headers, hip_flags, public_tree, require, unpack
from maya_width156_report import PREFIX, report

FLAG = 'DS4_TEST_WIDTH156'
DEFINE = '-D' + FLAG + '=1'
GUARD = '#if defined(DS4_TEST_WIDTH156) && DS4_TEST_WIDTH156 == 1\n'


def fixture(root):
    src = (root / MAIN).read_text()
    serial = src[src.index("while (!multi)"):src.index("// ---- SEVERAL CONVERSATIONS")]
    selected = "width156.get()" in serial
    begin = serial.index('        const double t1 = now_ms();')
    call = serial.index('                if (!round(')
    stop = serial.index('        const double t2 = now_ms();')
    flush = serial.index('counts142.report(')
    end = serial.index('        m.save_profile();', flush)
    require(begin < call < stop < flush < end, 'unexpected serial path')
    blocks = dict(round=src[src.index('float dspark_cum_default()'):src.index('struct Req {')],
                  init156='', call156=serial[call:serial.index(')) {', call) + 4], report156='')
    if selected:
        p = serial.index(GUARD, flush)
        blocks.update(init156=serial[serial.rindex(GUARD, 0, begin):begin],
                      report156=serial[p:serial.index('#endif', p)+6])
        require(0 < p < end and src.count('cost156->note(') == 4 and src.count('width156.get()') == 1,
                'missing observer site')
    for key, text in blocks.items():
        (root / (key + '.inc')).write_text(text + '\n')


def expected():
    # One tick per fixture clock read, with two identical DSpark calls per span.
    calls, kept, full, odds = Counter(), Counter(), Counter(), Counter()
    for band in [0, 0, 1, 1, 2]:
        for v in range(1, 16):
            key = band, 2, v + 1
            for a in range(v + 1):
                calls[key] += 2
                kept[key] += 2*a
                full[key] += 2*int(a == v)
                for i in range(min(v, a + 1)):
                    c = struct.unpack('=f', struct.pack('=f', ((i+a) % 11)/10))[0]
                    b = min(9, int(c*10))
                    odds[i+1, b, 0] += 2
                    odds[i+1, b, 1] += 2*(i < a)
    times = {key: (n, kept[key], full[key], n*2000000) for key, n in calls.items()}
    for key, a, dt in [((0, 0, 1), 0, 1), ((1, 1, 1), 0, 2), ((1, 3, 5), 3, 4),
                       ((2, 4, 6), 1, 2), ((0, 5, 5), 0, 2)]:
        times[key] = (1, a, int(a == key[-1]-1), dt*1000000)
    return times, {(p, b): (n, odds[p, b, 1]) for (p, b, i), n in odds.items() if not i and n}


def check(opt, tmp):
    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', DS4_TEST_ROUNDS142='1', DS4_SFX_EXT='1')
    _, ds = public_tree(tmp, opt.maya, env, True)
    root = ds.parents[1]
    cxx = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Iinclude', '-iquote', '.', '-Werror=format']
    if opt.sanitize:
        cxx.extend(['-g', '-fsanitize=address,undefined', '-fno-sanitize-recover=all'])
    cross = []
    if opt.inputs:
        require(opt.inputs.is_dir(), 'need cached inputs')
        sysroot = headers(tmp, opt.inputs, env)
        unpack(opt.llama, LLAMA, tmp / 'llama', env, 'ggml/include')
        _, prefix = hip_flags(opt.clang, sysroot)
        cross = [opt.clang, *prefix, '-x', 'c++', '-march=broadwell', '-ffp-contract=off',
                 '-D__HIP_PLATFORM_AMD__=1', '-DMAYA_NATIVE_EXPERTS=1', '-I../llama/ggml/include',
                 '-I' + str(sysroot / 'opt/rocm-7.2.4/include'), '-Werror=format']

    def run(*cmd, settings=env):
        return sp.run(cmd, check=True, cwd=root, env=settings, stdout=sp.PIPE, stderr=sp.PIPE).stderr

    def apply(label, reverse=False):
        run('git', 'apply', '--no-index', '--whitespace=error', *(['-R'] if reverse else []),
            TOOLS / ('maya-' + label + '.patch'))

    def build(enabled):
        flags = [DEFINE] if enabled else []
        fixture(root)
        exe = tmp / 'host'
        run(*cxx, *flags, TOOLS / 'maya_width156.cpp', SUFFIX, 'src/spec/draft_policy.cpp', '-o', exe)
        for setting in (('0', '11', '1') if enabled else ('1',)):
            options = dict(env, **{FLAG: setting})
            output = run(exe, settings=options).decode().splitlines()
            rejected = run(exe, 'reject', settings=options).decode().splitlines()
            if enabled and setting == '1':
                got, want = report(output, 681), expected()
                require(got == want, 'round timing, acceptance or confidence histogram mismatch')
                require(sum(s == PREFIX + 'invalid' for s in rejected) == 4, 'tree, extension, failure or cancel')
            else:
                require(len(output) == 681 and len(rejected) == 4 and
                        not any(s.startswith(PREFIX) for s in output + rejected), 'unexpected inactive marker')
        if cross:
            obj = tmp / 'main.o'
            run(*cross, *flags, '-c', MAIN, '-o', obj)
            raw = obj.read_bytes()
            require(raw[:4] == b'\x7fELF' and raw[18:20] == b'\x3e\x00', 'expected x86-64 ELF')
            require((PREFIX.encode() in raw) == enabled, 'diagnostic build switch')
            return raw

    apply('rounds142')
    before = (root / MAIN).read_bytes()
    control = build(False)
    apply('width156')
    require(build(False) == control, 'inactive object changed')
    build(True)
    apply('width156', True)
    require((root / MAIN).read_bytes() == before, 'failed to restore source')
    print('PASS  681 serial spans, six sources, three context bands, four rejected spans and exact reversal')
    if cross:
        print('PASS  Linux x86-64 main object identical with timing compiled out')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path, help='cached inputs for optional Linux compilation')
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    if bool(opt.inputs) != bool(opt.llama):
        parser.error('supply both --inputs and --llama for the offline cross-build')
    with tempfile.TemporaryDirectory(prefix='width156-') as name:
        check(opt, Path(name))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit('Width check failed. ' + (str(exc) if isinstance(exc, ValueError) else type(exc).__name__))
