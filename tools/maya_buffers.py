#!/usr/bin/env python3
"""Exercise Maya's prompt set selectors and scratch acquisition with synthetic host allocations."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import PIN, TOOLS, require, slice_code
from maya_hip_build import build_env

IQ, HEADER, GG, TYPES = ('src/ds4/ds4_' + name for name in ('iq.cu', 'iq.cuh', 'gguf.cu', 'gguf.cuh'))
EXL = 'include/maya/kernels/exl3.hpp'
TRIALS = {'light223': {IQ: 2}, 'scratch224': {GG: 1}, 'limit225': {IQ: 1, HEADER: 1, GG: 2}}
REPORT = TOOLS.parent / 'docs/data/maya-buffers.csv'


def one(src, prefix):
    match, = [s for s in src.splitlines() if s.startswith(prefix)]
    return match + '\n'


def extract(src):
    iq, h, gg = [src[k] for k in (IQ, HEADER, GG)]
    # Use the actual host functions. Keep the two device predicates and the
    # address formulas checked against the pinned source, stub arithmetic and HIP.
    for pattern in ('if (ne <= 0 || ne > NE) continue;', 'const size_t q0 = (size_t) e * kLightRows;',
                    'xq + (q0 + i) * K + (size_t) kb * 32', 'const int4 xa = xp[0], xb = xp[1];',
                    'xd[(q0 + i) * nsb + kb]', 'q[qr * k + at]', 'd[qr * (k / 32) + b]',
                    'if (i >= rows || rows > max_rows || b * 32 >= k) return;'):
        require(pattern in iq, 'unexpected light kernel')
    require('if (r0 >= hi || hi - lo <= a.skip_le) return;' in
            slice_code(gg, 'mx_set_kernel(const SetK a)', 'const int nr = min(BM,'), 'unexpected MX tile')
    public = slice_code(iq, 'bool light_gate_up(const SetArgs&', 'void set_mv_rows(')
    if 'int light_limit225(' in iq:
        public = one(iq, 'int light_limit225(') + public
    blocks = [
        'namespace x3 {', one(src[EXL], 'constexpr int kMaxMvJobs ='),
        one(src[EXL], 'constexpr int kMaxMvCols ='), '}',
        one(gg, 'constexpr int kMaxEnt ='), one(src[TYPES], 'constexpr int kTypeMXFP4 ='),
        slice_code(gg, 'constexpr int kMaxEmbd =', 'bool mx_geometry('),
        'namespace iq {', slice_code(h, 'constexpr int kQ2_K =', 'constexpr float kOaiAlpha'),
        one(h, 'inline int block_values('), slice_code(h, 'struct SetArgs {', '\n};') + '\n};',
        one(iq, 'constexpr int kWarps ='), one(iq, 'constexpr int kMXFP4 ='),
        one(iq, 'constexpr int kLightMaxExp ='), one(iq, 'constexpr int kLightRows ='),
        slice_code(iq, '#define DS4_IQ_SWITCH(t, F)', '// IQ1\'s token / window kernels:'),
        slice_code(iq, 'struct LightBuf {', '// (5 to 8 columns:'), public, '}',
    ]
    for role in ('gate_up', 'down'):
        caller = gg[gg.index('void set_' + role + '(const x3::SetArgs&'):]
        start = caller.index('    int skip = 0;')
        cut = caller.index('        q.tg = q.td = kTypeMXFP4;', start)
        stop = caller.index('    k.wbase = sa.wbase;', cut)
        blocks.extend(['void mx_' + role + '(iq::SetArgs sa, cudaStream_t s) {',
                       caller[start:caller.index('        iq::SetArgs q = iq_set(sa);', start)],
                       '        iq::SetArgs q = sa;', caller[cut:stop], '    tiles = k.skip_le;\n}'])
    return '\n'.join(blocks)


def run(tmp, maya, sanitize):
    env = build_env(tmp)
    stats = {}

    def git(*args):
        return sp.check_output(['git', *args], cwd=tmp, env=env)

    def snapshot():
        return {k: (tmp / k).read_text() for k in (IQ, HEADER, GG, TYPES, EXL)}

    for k in (IQ, HEADER, GG, TYPES, EXL):
        path = tmp / k
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git('-C', maya, 'show', '--no-textconv', '--no-ext-diff', PIN + ':' + k))
    base = snapshot()
    args = [os.environ.get('CXX', 'c++'), '-std=c++20', '-O1', '-Werror=return-type', '-I', tmp]
    if sanitize:
        args += ['-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    for label in ('control', *TRIALS):
        flags = []
        if label != 'control':
            patch = TOOLS / ('maya-' + label + '.patch')
            op = ('apply', '--no-index', '--whitespace=error')
            git(*op, patch)
            trial = snapshot()
            git(*op, '--reverse', patch)
            require(snapshot() == base, label + ' did not reverse')
            switch = 'DS4_TEST_' + label.upper()
            flags = ['-D' + switch + '=1']
            for path, body in trial.items():
                off, count = re.subn(r'^#if ' + switch + r' == 1 && defined\(__HIP_PLATFORM_AMD__\)\n(.*?)^#endif\n',
                                     lambda m: m[1].partition('#else\n')[2], body, flags=re.M | re.S)
                require(off == base[path] and count == TRIALS[label].get(path, 0), 'unexpected gate in ' + path)
        else:
            trial = base
        (tmp / 'buffers.inc').write_text(extract(trial))
        exe = tmp / label
        sp.run([*args, *flags, TOOLS / 'maya_buffers.cpp', '-o', exe], cwd=tmp, env=env, check=True)
        tests = []
        if label in ('control', 'light223'):
            tests += [('light', {}), ('disabled', {'DS4_IQ_LIGHT_MAX': '0'})]
        if label in ('control', 'scratch224'):
            tests += [('scratch', {})]
        if label in ('control', 'limit225'):
            tests += [('rows', {'DS4_IQ_LIGHT_MAX': str(n)}) for n in (0, 4, 8, 16)]
            tests += [('fast', {'DS4_PROMPT_FAST': '1'}), ('off', {'MAYA_DS4_NO_LIGHT': '1'}), ('default', {})]
        for mode, settings in tests:
            result = sp.run([exe, mode], env={**env, **settings}, cwd=tmp, text=True, capture_output=True)
            require(result.returncode == 0, label + ' ' + mode + ' failed\n' + result.stderr[-2500:])
            name, *fields = result.stdout.split()
            require(name == mode, 'wrong probe')
            key = mode + settings.get('DS4_IQ_LIGHT_MAX', '') if mode == 'rows' else mode
            require((label, key) not in stats, 'duplicate probe')
            stats[label, key] = {k: int(v) for k, v in (pair.split('=') for pair in fields)}
    return report(stats)


def report(stats):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(('trial', 'case', 'metric', 'control', 'candidate'))
    for label, key, fields in [
            ('light223', 'light', ('bytes', 'calls', 'retained_after_failure', 'cases', 'values')),
            ('light223', 'disabled', ('direct_call_bytes',)),
            ('scratch224', 'scratch', ('bytes', 'worst_retained', 'injection_points')),
            *(('limit225', k, ('pairs', 'missed', 'duplicated'))
              for k in ('rows0', 'rows4', 'rows8', 'rows16', 'fast', 'off', 'default'))]:
        for field in fields:
            writer.writerow((label, key, field, stats['control', key][field], stats[label, key][field]))
    return out.getvalue()


def validate(raw):
    readings = list(csv.DictReader(io.StringIO(raw)))
    got = {(r['trial'], r['case'], r['metric']): (int(r['control']), int(r['candidate'])) for r in readings}
    old, new = 512 * 16 * 8192, 384 * 16 * 5120
    expected = {
        ('light223', 'light', 'bytes'): (old * 9 // 8, new * 9 // 8),
        ('light223', 'light', 'calls'): (2, 1),
        ('light223', 'light', 'retained_after_failure'): (old, 0),
        ('light223', 'light', 'cases'): (384 * 2 * 2,) * 2,
        ('light223', 'light', 'values'): (384 * 16 * (5120 + 2304),) * 2,
        ('light223', 'disabled', 'direct_call_bytes'): (old * 9 // 8, 0),
    }
    sizes = [8 * 8192 * 4]
    for count in (16 * 8192, 16 * 8 * 8192, 8 * 16 * 32768):
        sizes.extend([count, count // 8])
    expected['scratch224', 'scratch', 'bytes'] = (sum(sizes),) * 2
    expected['scratch224', 'scratch', 'worst_retained'] = (sum(sizes[:-1]), 0)
    expected['scratch224', 'scratch', 'injection_points'] = (len(sizes),) * 2
    for case, limit in [('rows0', 0), ('rows4', 4), ('rows8', 8), ('rows16', 16),
                        ('fast', -1), ('off', 0), ('default', 16)]:
        missing = 0
        for largest in range(1, 65):
            cap = (4 if largest >= 32 else 16) if limit < 0 else limit
            if cap:
                missing += 2 * max(0, min(16, largest) - cap)
        expected['limit225', case, 'pairs'] = (64 * 65,) * 2
        expected['limit225', case, 'missed'] = (missing, 0)
        expected['limit225', case, 'duplicated'] = (0, 0)
    require(len(readings) == len(expected) and got == expected, 'wrong buffer observations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path, help='local Git repository with the pinned Maya commit')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--csv', action='store_true', help='write CPU measurements to stdout')
    opt = parser.parse_args()
    if not opt.maya:
        if opt.sanitize or opt.csv:
            parser.error('--sanitize and --csv require --maya')
        validate(REPORT.read_text())
        print('PASS  buffer arithmetic and MXFP4 coverage table')
    else:
        with tempfile.TemporaryDirectory(prefix='maya-buffers-') as tmp:
            data = run(Path(tmp).resolve(), opt.maya.resolve(), opt.sanitize)
        validate(data)
        if opt.csv:
            sys.stdout.write(data)
        else:
            require(data == REPORT.read_text(), 'replay differs from published data')
            print('PASS  scratch failures, retries, row coverage and exact patch reversal')
