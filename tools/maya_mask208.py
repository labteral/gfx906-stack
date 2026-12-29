"""Verify the DS4 rank131 destination search with and without membership reuse."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess as sp
import sys
import tempfile

import maya_vote138 as v
from maya_cache_replay import require
from maya_cpu_offline import BASE, TOOLS, public_tree, slice_code

PATCH = TOOLS/'maya-mask208.patch'
HOST = v.LAYERS_CSV.with_name('maya-mask208-host.csv')
FLAG = 'DS4_TEST_MASK208'
TAG = re.compile(r'ds4: mask208 on=([01]) checks=(\d+) protected=(\d+)')


def coverage(lines, active, minimum=65536):
    n = hits = 0
    for line in lines:
        if 'ds4: mask208' not in line:
            continue
        match = TAG.fullmatch(line.rstrip('\r\n'))
        require(match and int(match[1]) == active, 'wrong mode or protection mismatch')
        count, protected = map(int, match.groups()[1:])
        require(count == (1 if n == 0 else 65536 if n == 1 else n+65536), 'missing or repeated interval')
        require(0 <= protected-hits <= count-n, 'invalid protected increment')
        n, hits = count, protected
    require(n >= minimum, 'insufficient membership checks')
    return n, hits


def extract(tmp, path, headers, env, sanitize, timing):
    old = path.read_text()
    pcie = (headers/'ds4_pcie.hpp').read_bytes()
    require(hashlib.sha256(pcie).hexdigest() == v.PCIE, 'wrong PCIe header')
    cmd = ['git', 'apply', '--no-index', '--whitespace=error']
    for flags in (['--check'], [], ['--reverse', '--check'], ['--reverse']):
        sp.run(cmd+flags+[PATCH], cwd=path.parents[2], env=env, check=True)
        if not flags:
            new = path.read_text()
    require(old == path.read_text(), 'reverse mismatch')
    require(new.count('lane_take_win(') == 2 and
            new.count('land_dst(l, se[q], q, seq, ids, T, current208)') == 1, 'destination call site')
    fixture = (TOOLS/'maya_vote138.cpp').read_text()
    service = '                LaneTake lt;\n                if (lc >= 0) {\n'
    end = '                std::sort(picks.begin(), picks.end());'
    stop = '    // (serve_lane, a verify window'
    parts = {
        'allowed': slice_code(pcie.decode(), 'inline bool land_allowed(', '\n}\n') + '\n}\n',
        'lookup': slice_code(new, '    std::vector<uint32_t> seen123;', '    std::vector<unsigned> rc_stamp;'),
        'old_dst': slice_code(old, '    unsigned long long land_dst(', stop).replace('land_dst(', 'old_dst('),
        'land': slice_code(new, '    struct Mask208 {', stop),
        'old_serve': slice_code(old, service+"                    // Score next-window reuse", end),
        'serve': slice_code(new, service+"                    // The rank pass already", end),
        'order': slice_code(new, "        // the window's distinct experts: (tokens, expert)", '        const pcie::Costs& k ='),
        # Same binary input, warm planner, resident hits and completion model as replay 138.
        'types': slice_code(fixture, 'namespace pcie {', 'struct Fixture {'),
        'assign': slice_code(fixture, '    void assign(', '    void lane_take_win('),
        'visits': slice_code(fixture, '        unsigned next = 1;', '#include "serve.inc"'),
    }
    require(parts['assign'].count('const auto dst = land_dst(') == 1, 'warm planner')
    parts['assign'] = parts['assign'].replace('const auto dst = land_dst(', 'const auto dst = reserve(')
    if not timing:
        test = 'used = ids[t][j] == old;'
        require(parts['old_dst'].count(test) == parts['land'].count('if (known) {') == 1, 'counter placement')
        parts['old_dst'] = parts['old_dst'].replace(test, '{ ++comparisons; '+test+' }')
        parts['land'] = parts['land'].replace('if (known) {', 'if (known) { ++checks; hits += mask208->hit[old];')
    for key, code in parts.items():
        (tmp/f'{key}.inc').write_text(code)
    exe = tmp/'replay'
    flags = ['-O3'] if not sanitize else ['-O1', '-fsanitize=address,undefined',
                                          '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    if timing:
        flags.append('-DTIME_MASK208')
    sp.run([env.get('CXX', 'c++'), '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, '-I', tmp,
            TOOLS/'maya_mask208.cpp', '-o', exe], cwd=tmp, env=env, check=True)
    return exe


def verify(exe, env, payload, expected, masked, value='1', diagnostic='0', skip=0):
    on, audit = int(value == '1'), int(diagnostic == '1')
    child = dict(env, **{FLAG: value, FLAG+'_AUDIT': diagnostic})
    run = sp.run([exe, str(on), str(audit), str(skip)], cwd=exe.parent, env=child,
                 input=payload, capture_output=True, timeout=180)
    if run.returncode:
        # Only the test's own assertion or sanitizer diagnostics, never the input.
        raise ValueError(f'host check failed ({run.returncode})')
    rows = [tuple(map(int, row)) for row in csv.reader(io.StringIO(run.stdout.decode()))]
    require(rows[:-1] == expected, 'per-layer replay totals')
    n, comparisons, checks, hits = rows[-1]
    require(n == masked, 'wrong mask coverage')
    stderr = run.stderr.decode().splitlines()
    if masked:
        require(comparisons >= checks > hits > 0, 'missing protected or evictable slots')
        if audit:
            count, protected = coverage(stderr, on, 1)
            require(count == max(1, checks//65536*65536) and 0 <= hits-protected <= checks-count,
                    'audit did not cover replay')
    else:
        require(comparisons == checks == hits == 0, 'unexpected mask')
    if not (masked and audit):
        require(not any('ds4: mask208' in line for line in stderr), 'unexpected audit')
    return rows[-1]


def synthetic(exe, env):
    initial, groups = v.synthetic()
    slots = [len(row)-1 for row in initial]
    expected, decisions = v.reference(initial, groups, slots)
    # A zero coefficient table scales all frequency scores equally.
    data = v.payload(initial, groups, slots, bytes(40*385*384*2)) + decisions
    masked = sum(n > 1 for layer in groups for n, _, _ in layer)
    totals = verify(exe, env, data, expected, masked)
    for value in ('0', '1'):
        require(verify(exe, env, data, expected, masked, value, '1') == totals, 'audit changed counts')
    for value in ('0', '', '01', '11', '1 '):
        verify(exe, env, data, expected, 0, value, value)
    for fallback in (1, 2, 3):
        verify(exe, env, data, expected, 0, '1', '1', fallback)
    verify(exe, env, v.payload(initial, groups, slots, b'') + decisions, expected, 0, '1', '1')
    print('PASS  synthetic mask208 visits, comparisons, lookups, protected', *totals)


def archive(trace, timing):
    initial, windows, _ = v.read_trace(trace.read_bytes(), ordered=True)
    counts = [[(n, v.Counter(ids), misses) for n, ids, misses in layer] for layer in windows]
    table, fixed = io.BytesIO(), []
    for layer in counts:
        x = v.features(layer)
        fixed.append(v.forecast(x, x, fixed=True, output=table).astype('int32'))
    slots = [len(row)-1 for row in initial]
    detail = [row for row in v.load(v.LAYERS_CSV) if row['policy'] == 'rank131']
    require(slots == [row['slots'] for row in detail], 'slot budget')
    expected = [tuple(row[k] for k in v.FIELDS) for row in detail]
    out = io.BytesIO()
    out.write(struct.pack('<H', v.CUT))
    for i, ids in enumerate(initial):
        out.write(struct.pack('<3H', slots[i], ids[0], v.size(i) == v.IQ2))
    out.write(struct.pack('<H', 1))
    out.write(table.getvalue())
    eligible = 0
    for group in list(zip(*windows, strict=True))[v.CUT:]:
        width = group[0][0]
        out.write(struct.pack('<H', width))
        eligible += len(group) if width > 1 else 0
        for n, ids, _ in group:
            require(n == width, 'different widths')
            out.write(struct.pack(f'<{6*n}H', *ids))
    if not timing:
        actual, decisions = v.reference(initial, [layer[v.CUT:] for layer in counts], slots, fixed=fixed)
        require(actual == expected, 'Python oracle regression')
        out.write(decisions)
    return out.getvalue(), expected, eligible


def time_checks(rows):
    names = ('rank131', 'mask208')
    detail = [row for row in v.load(v.LAYERS_CSV) if row['policy'] == 'rank131']
    require(len(rows) == 24 and len(detail) == 40, 'timing coverage')
    for i, row in enumerate(rows):
        rep, pos = divmod(i, 2)
        require((int(row['round']), int(row['position']), row['policy']) == (rep, pos, names[(rep+pos)%2]),
                'timing order')
        require(int(row['windows']) == v.CUT and int(row['rows']) == 6255, 'timing rows')
        require(all(int(row[key]) == sum(r[key] for r in detail) for key in v.FIELDS), 'timing work')
        require(int(row['wall_ns']) > 0 and int(row['cpu_ns']) > 0, 'missing timing')
    for metric in ('wall_ns', 'cpu_ns'):
        a, b = ([int(row[metric])/1000/v.CUT for row in rows if row['policy'] == k] for k in names)
        change = [y-x for x, y in zip(a, b)]
        delta = statistics.median((y/x-1)*100 for x, y in zip(a, b))
        print(f'{metric}: {statistics.median(a):.2f} to {statistics.median(b):.2f} us/window, '
              f'paired {statistics.median(change):+.2f} us/window ({delta:+.2f}%), '
              f'{sum(d < 0 for d in change)}/12 faster', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--lab', type=Path, help='optional pinned lab source')
    parser.add_argument('--trace', type=Path, help='private route archive, requires NumPy')
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--audit-log', type=Path)
    parser.add_argument('--active', type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.audit_log or args.active is not None:
        if not args.audit_log or args.active is None or any((args.trace, args.maya, args.timing, args.sanitize, args.lab)):
            parser.error('use --audit-log and --active together, alone')
        with args.audit_log.open(errors='replace') as stream:
            print('PASS  checks and protected slots at last checkpoint', *coverage(stream, args.active))
        return
    if args.timing and (not args.trace or args.sanitize):
        parser.error('--timing requires --trace without --sanitize')
    if not args.maya:
        if args.trace or args.lab or args.sanitize:
            parser.error('--maya required to compile replay')
        with HOST.open() as stream:
            time_checks(list(csv.DictReader(stream)))
        return
    require(sys.byteorder == 'little', 'requires little endian')
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        require(TOOLS.parent not in tmp.parents, 'set TMPDIR outside checkout')
        env = {k: val for k, val in os.environ.items() if not k.startswith(('DS4_', 'MAYA_', 'GIT_'))}
        env.update(TMPDIR=str(tmp), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
                   GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_NO_LAZY_FETCH='1', GIT_ALLOW_PROTOCOL='file', LC_ALL='C')
        path, headers = public_tree(tmp, args.maya, env, False)
        if args.lab:
            raw = args.lab.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == BASE, 'wrong lab source')
            path.write_bytes(raw)
        exe = extract(tmp, path, headers, env, args.sanitize, args.timing)
        if not args.timing:
            synthetic(exe, env)
        if args.trace:
            data, expected, n = archive(args.trace, args.timing)
            if args.timing:
                result = sp.run([exe], cwd=tmp, env=dict(env, **{FLAG: '1'}), input=data,
                                capture_output=True, check=True, timeout=180)
                time_checks(list(csv.DictReader(io.StringIO(result.stdout.decode()))))
                sys.stdout.buffer.write(result.stdout)
            else:
                totals = verify(exe, env, data, expected, n)
                for value in ('0', '1'):
                    require(verify(exe, env, data, expected, n, value, '1') == totals, 'trace audit drift')
                verify(exe, env, data, expected, 0, '0')
                print('PASS  archive mask208 visits, comparisons, lookups, protected', *totals)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ImportError, OSError, sp.SubprocessError) as error:
        sys.exit(str(error) if isinstance(error, ValueError) else type(error).__name__)
