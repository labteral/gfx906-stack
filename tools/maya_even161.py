#!/usr/bin/env python3
"""Check the extracted #161 placement planner or audit one startup log offline.

--maya LOCAL_GIT [--sanitize] builds only the CPU planner with pinned Maya headers.
CXX overrides the compiler. On macOS --sanitize prefers installed Homebrew LLVM.
--log FILE --mode active|control checks all 41 placement records against the replay.
--compare BEFORE TRIAL AFTER also requires valid lane and rank131 startup diagnostics.
Off only checks rank readiness and marker absence in an uninstrumented control.
"""
import argparse
import csv
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, require
from maya_policy import balance, size
from maya_policy_replay import LAYERS_CSV

HERE = Path(__file__).resolve().parent
PATCH = HERE / 'maya-even161.patch'
UNITS = [size(i) for i in range(LAYERS)]
GROUPS = [[i for i, u in enumerate(UNITS) if u == t] for t in (IQ1, IQ2)]
STEP, RECENT, TRUNK = sum(UNITS), 5_453_383_680, 6_024_038_400


def replay():
    with LAYERS_CSV.open(newline='') as f:
        rows = list(csv.DictReader(f))

    def slots(policy):
        selected = [r for r in rows if r['policy'] == policy]
        require([int(r['layer']) for r in selected] == list(range(LAYERS)), 'public layer coverage')
        return [int(r['slots']) for r in selected]

    before, after = slots('rank131'), slots('rank131_even')
    require(balance(before) == after and sum(max(0, b-a) for a, b in zip(before, after)) == 56,
            'public redistribution')
    for counts in (before, after):
        require([sum(counts[i] for i in group) for group in GROUPS] == [561, 206], 'public format budgets')
        require(sum(x*u for x, u in zip(counts, UNITS)) == RECENT and RECENT + 2*STEP == TRUNK,
                'public byte budgets')
    return before, after


def exercise(exe, env, before, after):
    cases = []
    rejected = 0

    def add(rows, need=0, k=-1, expected=None):
        nonlocal rejected
        rejected += k < 0
        fields = [need, k]
        for (slots, unit, iq2), target in zip(rows, expected or [0]*LAYERS):
            fields.extend((slots, unit, int(iq2), target))
        cases.append(' '.join(map(str, fields)))

    def physical(counts):
        return [(n+2, u, u == IQ2) for n, u in zip(counts, UNITS)]

    def valid(counts):
        target = balance(counts)
        cap = min(counts) + 1
        for need in (0, 1, STEP-1, STEP, STEP+1, cap*STEP, cap*STEP+1, 2**64-1):
            want = (need + STEP - 1) // STEP
            k = min(want, cap)
            add(physical(counts), need, k if k == min(want, min(target)+1) else -1, target)

    valid(before)
    valid(after)  # idempotent, including a request capped equally in both layouts
    tie = [20 if u == IQ1 else 17 for u in UNITS]
    for group, extras in zip(GROUPS, (1, 2)):
        for i in group[:extras+1]:
            tie[i] += 1
        tie[group[-1]] -= 1
    want = balance(tie)
    require([i for i, n in enumerate(want) if n in (21, 18)] == [0, 2, 3], 'tie fixture')
    valid(tie)

    rng = random.Random(161)
    for _ in range(256):
        counts = before.copy()
        for group, total in zip(GROUPS, (561, 206)):
            # Uniform positive compositions of each fixed budget.
            cuts = [0, *sorted(rng.sample(range(1, total), len(group)-1)), total]
            for i, a, b in zip(group, cuts, cuts[1:]):
                counts[i] = b-a
        require(max(counts) <= 381, 'random capacity overflow')
        valid(counts)

    def redistribute(total1, total2, first):
        counts = [0]*LAYERS
        counts[0] = first
        for group, total in ((GROUPS[0][1:], total1-first), (GROUPS[1], total2)):
            q, r = divmod(total, len(group))
            for j, i in enumerate(group):
                counts[i] = q + (j < r)
        return counts

    valid(redistribute(561, 206, 381))  # one less than full
    for first in (-3, -2, -1, 0, 382, 383):
        add(physical(redistribute(561, 206, first)))
    # Include the same slot count at a different cost and the same cost at a different count.
    for a, b in ((560, 206), (561, 207), (560, 207), (561+83, 206-75)):
        add(physical(redistribute(a, b, 20)))
    rows = physical(before)
    for i, (n, u, iq2) in enumerate(rows):
        for bad in ((n, u+1, iq2), (n, u, not iq2), (n, IQ1 if iq2 else IQ2, not iq2)):
            add(rows[:i] + [bad] + rows[i+1:])
    rows[0], rows[2] = rows[2], rows[0]
    add(rows)  # preserve both budgets while moving whole formats
    sp.run([exe], input=str(len(cases))+'\n'+'\n'.join(cases)+'\n', text=True, env=env,
           cwd=exe.parent, check=True)
    print(f'PASS even161 replay and 256 random layouts, {len(cases)-rejected} accepted, {rejected} rejected')


KEYS = (b'moved k_before k_after tail_bytes chunk ram_copies draft_bytes '
        b'recent_bytes_before recent_bytes_after trunk_bytes_before trunk_bytes_after').split()
SUMMARY = re.compile(rb'ds4: even161 active=([01]) ' + b' '.join(k + rb'=(0|[1-9][0-9]{0,19})' for k in KEYS) + b'\n')
READY = b'ds4: rank131 table ready\n'


def coverage(lines, mode, before, after):
    """Read binary lines. Never include log contents or paths in diagnostics."""
    markers = []
    ready = False
    for line in lines:
        if line.startswith(b'ds4: rank131 table'):
            require(line == READY and not ready and not markers, 'unexpected rank table status')
            ready = True
        if b'even161' in line.lower():
            require(ready and mode in ('active', 'control') and len(markers) <= LAYERS and len(line) <= 512,
                    'unexpected even161 marker')
            markers.append(line)
    if mode == 'off':
        require(ready, 'missing rank131 startup')
        return
    require(len(markers) == LAYERS+1, 'incomplete even161 markers')
    match = SUMMARY.fullmatch(markers.pop())
    require(match, 'invalid even161 summary')
    active, moved, k0, k, tail, chunk, ram, draft, r0, r1, b0, b1 = map(int, match.groups())
    require(active == (mode == 'active') and moved == 56*active, 'wrong arm or movement')
    require(k0 == k <= min(before + after)+1 and tail == k*STEP, 'invalid tail')
    require(chunk <= 32768 and chunk % 16 == 0 and (chunk or not k), 'invalid chunk')
    # Each of three draft blocks has 128 experts, 31 fixed in VRAM and one spare slot.
    require(ram == 40*383 + 3*97 and draft > 0 and draft % (32*256) == 0 and draft + TRUNK < 2**64,
            'inconsistent RAM or draft allocation')
    require(r0 == r1 == RECENT and b0 == b1 == TRUNK, 'invalid byte accounting')
    if not active:
        after = before
    for i, line in enumerate(markers):
        n = after[i]+2
        expected = (f'ds4: even161 layer={i} unit={UNITS[i]} before={before[i]} after={after[i]} '
                    f'slots={n} main={n-k}\n')
        require(line == expected.encode(), 'invalid layer order, format, capacity or allocation')
    return k, chunk, ram, draft


def compare(paths, before, after):
    from maya_startup155 import audit
    audit(paths)
    stats = []
    for path, mode in zip(paths, ('control', 'active', 'control'), strict=True):
        with path.open('rb') as f:
            stats.append(coverage(f, mode, before, after))
    require(len(set(stats)) == 1, 'mismatched allocation or borrowing')


def check_logs(src, before, after):
    # Use the actual C format strings with synthetic values. No engine state or process log needed.
    formats = re.findall(r'std::fprintf\(stderr,\s*("ds4: even161 (?:layer|active)=[^"]*"(?:\s*"[^"]*")*)', src)
    require(len(formats) == 2, 'missing startup formats')
    layer, summary = [re.sub(r'%(zu|llu)', '%d', ''.join(re.findall(r'"([^"]*)"', s))).replace(r'\n', '\n')
                      for s in formats]

    def records(k, ram=15611, draft=96*IQ2, active=1):
        rows = [(layer % (i, UNITS[i], a, b, b+2, b+2-k)).encode()
                for i, (a, b) in enumerate(zip(before, after if active else before))]
        total = summary % (active, 56*active, k, k, k*STEP, 4096, ram, draft, RECENT, RECENT, TRUNK, TRUNK)
        return rows + [total.encode()]

    coverage([READY], 'off', before, after)
    for k in (0, 1, min(before)+1):
        trial = coverage([READY, b'other\xff\n', *records(k)], 'active', before, after)
        control = coverage([READY, *records(k, active=0)], 'control', before, after)
        require(trial == control, 'matched plan')
    lines = records(2)
    bad = [lines[::-1], lines+lines, lines[:-1]+[lines[-1].rstrip()],
           [lines[0].replace(b'layer=0', b'layer=00')]+lines[1:],
           [b'prefix '+lines[0]]+lines[1:], lines+[b'DS4_TEST_EVEN161 rejected\n'],
           lines+[b'ds4: even161 unknown\n'], records(min(before)+2), records(2, 40*383+97, 0),
           records(2, 40*383, 32*IQ1), records(2, 40*383+97, 32*IQ1+1)]
    for key in b'layer unit before after slots main'.split():
        bad.append([re.sub(key+rb'=\d+', key+b'=9999', lines[0])] + lines[1:])
    for i in range(len(lines)):
        bad.extend((lines[:i]+lines[i+1:], lines[:i]+[lines[i]]+lines[i:]))
    for key in [b'active', *KEYS]:
        bad.append(lines[:-1]+[lines[-1].replace(key+b'=', key+b'=-')])
    for key in KEYS:
        bad.append(lines[:-1]+[re.sub(key+rb'=\d+', key+b'=1', lines[-1])])
    controls = [lines, [lines[0]], [b'DS4_TEST_EVEN161 rejected\n'], [READY], [b'ds4: rank131 table rejected\n']]
    bad += [records(2, active=0), records(2, ram=15610), records(2, draft=0)]
    for mode, examples in [('active', bad), ('control', [lines, lines[:-1]+records(2, active=0)[-1:]]),
                           ('off', controls)]:
        for sample in examples:
            try:
                coverage([READY, *sample], mode, before, after)
            except ValueError:
                continue
            raise ValueError('accepted invalid startup markers')
    print(f'PASS even161 log checks, {len(bad)+len(controls)+2} invalid inputs rejected')


def build_model(tmp, env, cc, hip, label):
    """Compile the real host and device translation unit, then extract its single GPU object."""
    from maya_linux import bundles
    obj = tmp/(label+'.o')
    sp.run([*hip, '-cuid=maya_even161', '-Werror=format', '-fno-fast-math',
            '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
            '-c', 'src/ds4/ds4_model.cu', '-o', obj], cwd=tmp/'maya', env=env, check=True)
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=tmp)
    data = obj.read_bytes()
    for msg in (b'DS4_TEST_EVEN161\0', b'DS4_TEST_EVEN161_AUDIT\0', b'ds4: even161 active=',
                b'ds4: even161 layer=', b'DS4_TEST_EVEN161 rejected:'):
        require((msg in data) == (label == 'trial'), 'missing or unexpected placement code')
    fat = tmp/(label+'.fat')
    tool('llvm-objcopy', '--dump-section', '.hip_fatbin='+str(fat), obj, os.devnull)
    image, = bundles(fat.read_bytes())
    code = tmp/(label+'.co')
    code.write_bytes(image)
    require(not tool('llvm-nm', '-u', code).strip(), 'unresolved device symbols')
    return image


def verify(opt, tmp, before, after):
    from maya_cpu_offline import public_tree
    from maya_hip_build import build_env

    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent),
               CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
    model, ds = public_tree(tmp, opt.maya, env, True)
    root = tmp / 'maya'
    original = model.read_bytes()

    def apply(*flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error-all', *flags, PATCH],
               cwd=root, env=env, check=True)

    apply('--check')
    if opt.inputs:
        from maya_hip_build import headers, hip_flags
        from maya_ne143 import ARCH
        cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
        env.update(SOURCE_DATE_EPOCH='1797813608', PATH=str(cc.parent)+os.pathsep+env['PATH'])
        hip, _ = hip_flags(cc, headers(tmp, opt.inputs, env), ARCH)
        reference = build_model(tmp, env, cc, hip, 'control')
    apply()
    src = model.read_text()
    start, stop = '// BEGIN EVEN161', '// END EVEN161'
    require(src.count(start) == src.count(stop) == 1, 'planner boundaries')
    body = src[src.index(start):src.index(stop)]
    require(body.count('struct Even161 {') == 1, 'planner extraction')
    (tmp / 'even161.inc').write_text(body)
    exe = tmp / 'planner'
    flags = ['-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror=format']
    if opt.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    # Apple's ASan can fail before main on macOS. Keep an explicit toolchain selection intact.
    brew = '/opt/homebrew/opt/llvm/bin/clang++'
    default = brew if opt.sanitize and sys.platform == 'darwin' and Path(brew).is_file() else 'c++'
    cxx = shlex.split(os.environ.get('CXX', default))
    sp.run([*cxx, *flags, '-I', tmp, '-I', ds, HERE / 'maya_even161.cpp', '-o', exe],
           cwd=tmp, env=env, check=True)
    exercise(exe, env, before, after)
    check_logs(src, before, after)
    if opt.inputs:
        require(build_model(tmp, env, cc, hip, 'trial') == reference, 'device code changed')
        print(f'PASS both Linux host objects, identical {len(reference):,}-byte gfx906 image')
    apply('-R', '--check')
    apply('-R')
    require(model.read_bytes() == original, 'even161 reversal mismatch')
    print('PASS public rank131 patch and byte-exact reversal')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya', type=Path)
    source.add_argument('--log', type=Path)
    source.add_argument('--compare', type=Path, nargs=3, metavar=('BEFORE', 'TRIAL', 'AFTER'))
    parser.add_argument('--mode', choices=('off', 'control', 'active'))
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path, help='optional pinned HIP inputs for host and device code')
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    before, after = replay()
    if opt.log or opt.compare:
        if bool(opt.log) != bool(opt.mode) or opt.sanitize or opt.inputs:
            parser.error('use --log FILE --mode off|control|active or --compare BEFORE TRIAL AFTER')
        try:
            if opt.compare:
                compare(opt.compare, before, after)
                print('PASS  three independent startup logs, expected placement and unchanged memory budget')
                return
            with opt.log.open('rb') as f:
                coverage(f, opt.mode, before, after)
        except OSError:
            sys.exit('FAIL cannot read startup log')
        except ValueError:
            sys.exit('FAIL invalid or incomplete startup markers')
        print('PASS no even161 markers in rank131 startup' if opt.mode == 'off'
              else 'PASS even161 '+opt.mode+' matches the 40-layer public replay')
    else:
        if opt.mode:
            parser.error('--mode requires --log')
        require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
        with tempfile.TemporaryDirectory(prefix='even161-') as name:
            verify(opt, Path(name).resolve(), before, after)


if __name__ == '__main__':
    main()
