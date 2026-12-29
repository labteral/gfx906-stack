"""Offline checks and numeric report for one serial rank131 + rounds142 session.

Apply maya-sample150.patch last. Clean-rebuild with -DDS4_TEST_SAMPLE150=1
and set DS4_TEST_SAMPLE150=1 at runtime. Leave DS4_PROF and DS4_LAYOUT_PROBE
off. The first eligible async target window is 1. Each sampled window emits
three sample150g rows in rotation order. Normal teardown emits sample150_end
with the eligible count. For a capture without teardown supply --windows
from an independent count of eligible forwards, including plain steps.

Times are intervals on the main stream. Attention includes entry and Engram.
Fetch includes publication and readiness stalls. Bytes are scheduled matrix
reads rounded per 16-byte load. CPU picks count assignments after the split.
CPU groups count distinct experts assigned to those picks in that layer.
Wait measures remaining response latency. Routed sums resident, gate and
down, including grouping and quantization. Post includes any final D2D copy.
The report normalizes by evaluated rows of sampled layers only. Sampling
can perturb scheduling.
"""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import statistics
import subprocess as sp
import sys
import tempfile
from collections import defaultdict
from typing import NamedTuple

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
FLAG = 'DS4_TEST_SAMPLE150'
STAGES = 'attention router_shared resident fetch gate down wait combine post'.split()
OFFSETS = (0, 13, 27)
UNITS = ('ds4_model.cu', 'ds4_gguf.cu')
GUARD = re.compile(r'^#if DS4_TEST_SAMPLE150 == 1\n(.*?)^#endif\n', re.M | re.S)


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Sample(NamedTuple):
    window: int
    layer: int
    width: int
    path: int
    pulls: int
    payload: int
    cpu: int
    ms: tuple
    groups: int | None = None


def parse(lines, windows=None):
    rows, sizes, end = [], {}, None
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith('sample150'):
            continue
        require(end is None, 'duplicate session or data after footer')
        if fields[0] == 'sample150_end':
            require(len(fields) == 2 and re.fullmatch('[0-9]{1,20}', fields[1]), 'bad footer')
            end = int(fields[1])
            continue
        counts = fields[0] == 'sample150g'
        start = 9 if counts else 8
        require((counts or fields[0] == 'sample150') and len(fields) == start + len(STAGES) and
                all(re.fullmatch('[0-9]{1,20}', f) for f in fields[1:start]) and
                all(re.fullmatch(r'[0-9]{1,12}\.[0-9]{6}', f) for f in fields[start:]), 'invalid observer record')
        require(not rows or counts == (rows[0].groups is not None), 'mixed observer versions')
        r = Sample(*map(int, fields[1:8]), tuple(map(float, fields[start:])), int(fields[8]) if counts else None)
        group, j = divmod(len(rows), 3)
        require(r.window == 1 + 8 * group and r.layer == (group + OFFSETS[j]) % 40, 'cadence or layer order')
        require(1 <= r.width <= 16 and r.path == (1 if r.width == 1 else 2) and
                (j == 0 or r.width == rows[-1].width), 'inconsistent path or width')
        require(r.pulls <= 16 and r.pulls + r.cpu <= 6 * r.width and
                bool(r.pulls) == bool(r.payload), 'invalid lane counts')
        if counts:
            require(r.groups <= r.cpu <= r.groups * r.width, 'impossible CPU group count')
        if r.pulls:
            size, rem = divmod(r.payload, r.pulls)
            require(rem == 0 and size % 16 == 0 and sizes.setdefault(r.layer, size) == size, 'invalid matrix bytes')
        require(all(math.isfinite(v) and v >= 0 for v in r.ms) and sum(r.ms) > 0 and
                (r.path == 1 or r.ms[2] == 0), 'invalid stage times')
        rows.append(r)
    if windows is not None:
        require(end is None or end == windows, 'window count disagrees with footer')
        end = windows
    require(end is not None and end > 0 and len(rows) == 3 * ((end + 7) // 8),
            'missing footer or incomplete session')
    return rows


def cpu_report(rows, by_width, stream):
    """Partition measured wait within each path, optionally within each width."""
    groups, totals = defaultdict(list), defaultdict(float)
    wait = STAGES.index('wait')
    for r in rows:
        require(r.groups is not None, 'distinct CPU counts require sample150g')
        key = (r.path, r.width if by_width else 0)
        bucket = 0 if not r.groups else 1 if r.groups <= 3 else 2 if r.groups <= 6 else 3
        groups[(*key, bucket)].append(r)
        totals[key] += r.ms[wait]
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['path', 'width', 'distinct_cpu', 'samples', 'layers', 'rows', 'cpu_groups', 'cpu_picks',
                     'pulls', 'scheduled_bytes', 'wait_ms', 'wait_share_pct', 'median_wait_us', 'p95_wait_us'])
    for (path, width, bucket), batch in sorted(groups.items()):
        times = sorted(r.ms[wait] for r in batch)
        elapsed, total = sum(times), totals[path, width]
        share = f'{100*elapsed/total:.6f}' if total else ''
        writer.writerow([path, width, ('0', '1-3', '4-6', '7+')[bucket], len(batch),
                         len({r.layer for r in batch}), sum(r.width for r in batch),
                         sum(r.groups for r in batch), sum(r.cpu for r in batch),
                         sum(r.pulls for r in batch), sum(r.payload for r in batch), f'{elapsed:.6f}', share,
                         f'{1000*statistics.median(times):.6f}', f'{1000*times[math.ceil(0.95*len(times))-1]:.6f}'])


def report(rows, group, stream):
    if group in ('cpu', 'width-cpu'):
        return cpu_report(rows, group == 'width-cpu', stream)
    groups = defaultdict(list)
    for r in rows:
        key = (r.path, r.layer if 'layer' in group else -1, r.width if 'width' in group else 0)
        groups[key].append(r)
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['path', 'layer', 'width', 'samples', 'layers', 'rows', 'pulls', 'scheduled_bytes', 'cpu_picks',
                     *[s + '_us_per_row' for s in STAGES + ['routed', 'total']]])
    for key, batch in sorted(groups.items()):
        n = sum(r.width for r in batch)
        times = [sum(col) for col in zip(*(r.ms for r in batch))]
        times += [times[2] + times[4] + times[5], sum(times)]
        writer.writerow([*key, len(batch), len({r.layer for r in batch}), n, sum(r.pulls for r in batch),
                         sum(r.payload for r in batch), sum(r.cpu for r in batch),
                         *(f'{1000 * t / n:.6f}' for t in times)])


def fixture_files(ds, tmp):
    """Use actual dispatch bodies and guarded model sites against CPU stand-ins."""
    gg = (ds / 'ds4_gguf.cu').read_text()
    header = (ds / 'ds4_gguf.cuh').read_text()

    def cut(text, start, stop):
        i = text.index(start)
        return text[i:text.index(stop, i)]

    dispatch = 'void moe_gate_up(const x3::MoeArgs&'
    (tmp / 'gg.inc').write_text(
        cut(gg, '__device__ __forceinline__ float combine(', '// a Q8_0 block') +
        cut(gg, 'struct CombArgs {', '// ---------------------------------------------------------------- the prompt') +
        cut(header, dispatch, 'void set_gate_up(') + cut(gg, dispatch, '\nnamespace {'))
    model = (ds / 'ds4_model.cu').read_text()
    keys = ('member close publish1 publish2 begin collect select attention shared resident fetch1 gate wait '
            'token fetch2 multi combine post').split()
    blocks = [m[0] for m in GUARD.finditer(model)]
    if not blocks:
        # Run the pristine rank131 dispatch in the identical fixture.
        blocks = [''] * len(keys)
        for key, call in [('token', '} else if (mx) gg::moe_down(ma,'), ('multi', 'ok_win = gg::win_experts(wa, s);')]:
            blocks[keys.index(key)], = [line for line in model.splitlines(True) if call in line]
    require(len(blocks) == len(keys), 'unexpected model hook count')
    for key, block in zip(keys, blocks):
        (tmp / (key + '.inc')).write_text(block)


def verify_samples(data):
    rows = parse(data.splitlines(), 640)
    for path in (1, 2):
        subset = [r for r in rows if r.path == path]
        require(len(subset) == 120 and {r.layer for r in subset} == set(range(40)), 'coverage')
    for r in rows:
        i = r.window - 1
        t = 1 if i < 320 else 2 + i // 8 % 15
        pulls = (i + r.layer) % min(6 * t + 1, 17)
        times = (1, 2, 3, 4, 3, 6, 7, 8, 9) if t == 1 else (1, 2, 0, 4, 8, 6, 7, 8, 9)
        cpu = (6 * t - pulls) % 19
        groups = cpu if t == 1 else cpu - cpu//3
        require((r.width, r.pulls, r.payload, r.cpu, r.groups, r.ms) == (t, pulls, pulls * 64, cpu, groups, times),
                'incorrect event boundaries or lane publication')
    for mode, count in [('width', 16), ('layer', 80), ('layer-width', 160), ('path', 2)]:
        output = io.StringIO()
        report(rows, mode, output)
        groups = list(csv.DictReader(output.getvalue().splitlines()))
        require(len(groups) == count and sum(int(g['samples']) for g in groups) == 240 and
                sum(int(g['rows']) for g in groups) == 1200, 'incorrect grouped totals')
        if mode == 'path':
            by_path = groups
    for path, group in enumerate(by_path, 1):
        subset = [r for r in rows if r.path == path]
        n = sum(r.width for r in subset)
        pulls = sum(r.pulls for r in subset)
        expected = (12, 43) if path == 1 else (14, 45)
        require([int(group[k]) for k in ('path', 'samples', 'layers', 'rows', 'pulls', 'scheduled_bytes')] ==
                [path, 120, 40, n, pulls, pulls * 64], 'incorrect path totals')
        for stage, cost in zip(('routed', 'total'), expected):
            require(group[stage + '_us_per_row'] == f'{120000 * cost / n:.6f}', 'incorrect row normalization')
    lines = data.splitlines()
    require(parse(lines[:-1], 640) == rows, 'external eligible count')
    for mode in ('cpu', 'width-cpu'):
        output = io.StringIO()
        report(rows, mode, output)
        parts = list(csv.DictReader(output.getvalue().splitlines()))
        require({r['distinct_cpu'] for r in parts} == {'0', '1-3', '4-6', '7+'}, 'missing CPU band')
        require(sum(int(r['cpu_groups']) for r in parts) == sum(r.groups for r in rows) and
                sum(int(r['cpu_picks']) for r in parts) == sum(r.cpu for r in rows), 'group counter mismatch')
        for r in parts:
            require(float(r['median_wait_us']) == float(r['p95_wait_us']) == 7000 and
                    float(r['wait_ms']) == int(r['samples'])*7, 'wait statistic')
        for key in {(r['path'], r['width']) for r in parts}:
            share = sum(float(r['wait_share_pct']) for r in parts if (r['path'], r['width']) == key)
            require(abs(share-100) < 0.000003, 'wait attribution')

    def corrupt(col, value):
        fields = lines[0].split()
        fields[col] = value
        return [' '.join(fields), *lines[1:]]

    for bad in (lines[1:], lines[:-1], lines[:-4] + lines[-1:], lines[::-1], lines + lines,
                ['sample150 0'], corrupt(1, '8'), corrupt(2, '1'), corrupt(3, '0'), corrupt(4, '2'),
                corrupt(5, '17'), corrupt(6, '9'), corrupt(7, '7'), corrupt(8, '0'), corrupt(8, '7'),
                corrupt(8, 'nan'), corrupt(9, '-1.000000')):
        try:
            parse(bad)
        except ValueError:
            continue
        raise ValueError('accepted invalid capture')


def verify(opt, tmp):
    from maya_cpu_offline import PIN, PUBLIC, unpack
    from maya_hip_build import build_env, headers, hip_flags

    env = build_env(tmp)
    # The upstream lane calibration key contains __DATE__ and __TIME__.
    env.update(GIT_OPTIONAL_LOCKS='0', SOURCE_DATE_EPOCH='1')
    root = tmp / 'maya'
    unpack(opt.maya, PIN, root, env, *([] if opt.inputs else ['src/ds4']))
    ds = root / 'src/ds4'
    cross = []
    if opt.inputs:
        require(opt.inputs.is_dir(), 'supply a local package directory')
        sysroot = headers(tmp, opt.inputs, env)
        hip, prefix = hip_flags(opt.clang, sysroot)
        cpu = [opt.clang, *prefix, '-x', 'c++', '-march=broadwell', '-ffp-contract=off',
               '-D__HIP_PLATFORM_AMD__=1', '-DMAYA_NATIVE_EXPERTS=1', '-I' + str(sysroot / 'opt/rocm-7.2.4/include')]
        cross = [(hip, f, ('--offload-host-only', '--offload-device-only')) for f in UNITS]
        cross.append((cpu, 'ds4_main.cpp', ('',)))  # CLI includes the GGUF header
        print('PASS local HIP inputs and bitcode hashes', flush=True)

    def run(*cmd, settings=env):
        try:
            return sp.run(cmd, check=True, capture_output=True, env=settings, cwd=root)
        except sp.CalledProcessError as exc:
            # Keep diagnostics independent of absolute source and compiler paths.
            stage = ('patch application or reversal' if cmd[0] == 'git' else 'host fixture execution'
                     if cmd[0] == exe else 'preprocessing' if '-E' in cmd else 'syntax check'
                     if '-fsyntax-only' in cmd else 'host fixture compilation')
            raise ValueError(f'{stage} failed (exit {exc.returncode})') from None

    def apply(name, reverse=False):
        run('git', 'apply', '--no-index', '--whitespace=error', *(['-R'] if reverse else []),
            TOOLS / ('maya-' + name + '.patch'))

    def snapshot():
        return {p.name: p.read_bytes() for p in ds.iterdir() if p.is_file()}

    def preprocess(flags):
        return [hashlib.sha256(run(*cc, *flags, *([side] if side else []), '-E', '-P',
                                   'src/ds4/' + name).stdout).digest()
                for cc, name, sides in cross for side in sides]

    exe = tmp / 'fixture'

    def build(flags):
        check = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if opt.sanitize else []
        run(os.environ.get('CXX', opt.clang if opt.sanitize else 'c++'), '-std=c++17', '-O2', '-Werror=format',
            '-ffp-contract=off', '-I', tmp, '-I', ds, *check, *flags, TOOLS / 'maya_sample150.cpp', '-o', exe)

    def exercise(value=None, fault=0):
        proc = run(exe, str(fault), settings=env if value is None else {**env, FLAG: value})
        return tuple(map(int, proc.stdout.split())), proc.stderr.decode('ascii')

    clean = snapshot()
    base = ('plan105', 'cache123', 'rank131', 'rounds142')
    for label in base:
        apply(label)
    control = snapshot()
    require(hashlib.sha256(control[UNITS[0]]).hexdigest() == PUBLIC, 'rank131 mismatch')
    fixture_files(ds, tmp)
    build([])
    reference, silent = exercise('1')
    require(reference[0] and reference[1:] == (0, 0, 0) and not silent, 'bad baseline')
    original = preprocess([])
    apply('sample150')
    changed = snapshot()
    require(set(changed) == set(control) | {'ds4_sample150.cuh'}, 'unexpected files')
    for name, old in control.items():
        raw = changed[name]
        if name in (*UNITS, 'ds4_gguf.cuh'):
            # Alternate signatures and calls may only pass the observer and
            # spell out the existing default skip_combine=false.
            for block in GUARD.findall(raw.decode()):
                on, alt, off = block.partition('#else\n')
                if alt:
                    on = re.sub(r',\s+sample150::Row\* obs(?: = nullptr)?', '', on)
                    on = re.sub(r'(?:, false)?, obs\);', ');', on)
                    require(on == off, 'numerical dispatch changed')
            raw = GUARD.sub(lambda m: m[1].partition('#else\n')[2], raw.decode()).encode()
        require(raw == old, 'disabled source changed')
    added = '\n'.join(line for line in (TOOLS / 'maya-sample150.patch').read_text().splitlines() if line.startswith('+'))
    require(not re.search(r'Synchronize|StreamWaitEvent|EventQuery|Memcpy|\.wait\(|wait_seq\(|pdl_launch\(', added),
            'new wait, launch or copy')
    fixture_files(ds, tmp)
    build([])
    require(exercise('1') == (reference, ''), 'disabled build differs')
    enabled = ['-D' + FLAG + '=1']
    build(enabled)
    for value in (None, '', '0', '01', '11', '-1'):
        require(exercise(value) == (reference, ''), 'runtime opt-in')
    stats, data = exercise('1')
    require(stats == (reference[0], 30, 2280, 2040), 'dispatch or event use changed')
    verify_samples(data)
    for fault in range(1, 8):
        result, trace = exercise('1', fault)
        require(result[0] == reference[0] and trace == 'sample150 0\n', 'error handling')
    print('PASS CPU dispatch, combine, runtime gates, 640 eligible windows, 240 samples, 40 layers, seven faults', flush=True)
    if opt.sanitize:
        print('PASS host fixture ASan and UBSan', flush=True)
    if cross:
        for flags in ([], ['-D' + FLAG + '=0']):
            require(preprocess(flags) == original, 'disabled host or device preprocessing differs')
        print('PASS identical disabled host and gfx906 preprocessing (undefined and zero)', flush=True)
        for cc, name, sides in cross:
            run(*cc, *enabled, '-Werror=format', '-fsyntax-only', 'src/ds4/' + name)
            print('PASS enabled syntax', name, 'host and gfx906' if len(sides) == 2 else 'host', flush=True)
    apply('sample150', True)
    require(snapshot() == control, 'observer reversal')
    for label in reversed(base):
        apply(label, True)
    require(snapshot() == clean, 'base reversal')
    print('PASS exact reversal to rank131 + rounds142 and to the pinned archive')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya', type=Path, help='local pinned Git source for the offline tests')
    source.add_argument('--log', type=Path, help='one capture, reads only sample150 records')
    parser.add_argument('--inputs', type=Path, help='local maya_hip_inputs.csv packages for full HIP syntax')
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true', help='host fixture ASan and UBSan with CXX or --clang')
    parser.add_argument('--windows', type=int, help='expected eligible forward count')
    parser.add_argument('--group', choices=('path', 'layer', 'width', 'layer-width', 'cpu', 'width-cpu'), default='layer',
                        help='always separate token and window paths, -1 layer and 0 width denote pooled values')
    opt = parser.parse_args()
    if opt.log:
        require(not opt.inputs and not opt.sanitize, 'use --inputs and --sanitize with --maya')
        with opt.log.open(errors='replace') as f:
            report(parse(f, opt.windows), opt.group, sys.stdout)
    else:
        require(opt.windows is None, 'use --windows with --log')
        with tempfile.TemporaryDirectory(prefix='sample150-') as name:
            verify(opt, Path(name).resolve())


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit('Sample150 failed. ' + (str(exc) if type(exc) is ValueError else type(exc).__name__))
