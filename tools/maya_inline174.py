#!/usr/bin/env python3
"""Check host publication of fully mapped requests, without a GPU or private inputs."""
import argparse
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import TOOLS, public_tree, require, slice_code
from maya_hip_build import build_env
from maya_startup155 import TIMEOUT

MARK = re.compile(r'ds4: inline174 on=([01]) batches=(\d{1,15}) eligible=(\d{1,15}) '
                  r'experts=(\d{1,15}) late=(\d{1,15})')


def coverage(lines, active):
    last = (0, 0, 0, 0)
    for line in lines:
        require(not line.startswith(("ds4: PCIe lane: the device's pull", 'ds4: PCIe lane: reading a streamed',
                                     'ds4: rank131 table rejected')) and
                not (line.startswith('ds4 landing:') and 'MISMATCH' in line), 'pull or landing error')
        if not line.startswith('ds4: inline174'):
            continue
        m = MARK.fullmatch(line.rstrip('\r\n'))
        require(m and int(m[1]) == active, 'missing or wrong mode')
        totals = tuple(map(int, m.groups()[1:]))
        calls, count, experts, late = (a-b for a, b in zip(totals, last))
        require(calls == (1 if not last[0] else 255 if last[0] == 1 else 256), 'missing or duplicated report')
        require(0 <= count <= calls and count <= experts <= 16*count and 0 <= late <= count*active,
                'inconsistent coverage')
        last = totals
    require(last[0] >= 256 and last[1] > 0, 'insufficient mapped coverage')
    return last


def extract(tmp, path, headers, env):
    patch = TOOLS / 'maya-inline174.patch'
    old = path.read_text()
    git = ['git', 'apply', '--no-index', '--whitespace=error']
    sp.run([*git, patch], cwd=tmp/'maya', env=env, check=True)
    new = path.read_text()
    sp.run([*git, '-R', patch], cwd=tmp/'maya', env=env, check=True)
    require(path.read_text() == old, 'bad reversal')
    require(new.count('lt.ab < 0 && !lt.ab_split);') == 2 and
            new.count('lane_go(l, di, n, slot, ex, ln_cal_pull, seq);') == 1, 'check callers')
    pull = (headers/'ds4_pcie.cuh').read_text()
    (tmp/'pull.inc').write_text(slice_code(pull, 'constexpr int kPullEnt =', '// the device\'s clock in ns'))
    zc = (slice_code(new, '    bool zc_ok(', '    bool zc_layer_full(') +
          slice_code(new, '    const uint8_t* zc_mat(', '    // Load FITQ routed experts'))
    (tmp/'zc.inc').write_text(zc)
    for name, src in (('original', old), ('trial', new)):
        text = (slice_code(src, '    struct LaneJob {', '    // a request\'s split, serve_lane') +
                slice_code(src, '    void lane_copy(int j)', '    // expert e of layer l in RAM now'))
        if name == 'trial':
            init = slice_code(new, '                    C.fixed174 =', '                    std::fprintf(stderr, "ds4: fixed planner')
            drain = slice_code(new, '        if (ln_job.n > 0 && ln_job.inline174)', '\n    }')
            text += '    void configure(LaneCls& C) {\n' + init + '    }\n    void drain() {\n' + drain + '\n    }\n'
        (tmp/(name+'.inc')).write_text(text)


def run(opt):
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp, opt.maya.resolve(), env, False)
        extract(tmp, path, headers, env)
        exe = tmp/'host'
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        sp.run([opt.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', '-pthread', *flags, '-I', tmp,
                TOOLS/'maya_inline174.cpp', '-o', exe], cwd=tmp, env=env, check=True)
        for mode, value, audit, token in (
                (0, None, '0', '0'), (0, '01', '0', '0'), (0, '1 ', '0', '0'),
                (1, '1', '01', '0'), (2, '1', '1', '0'), (5, '0', '1', '0'),
                (3, '1', '0', '0'), (4, '1', '0', None), (4, '1', '0', '00'), (4, '1', '0', '1')):
            settings = dict(DS4_TEST_INLINE174=value, DS4_TEST_INLINE174_AUDIT=audit, DS4_STREAM_TOKEN_AB=token)
            result = sp.run([exe, str(mode)], cwd=tmp, env={**env, **{k:v for k,v in settings.items() if v is not None}},
                            text=True, capture_output=True, timeout=60)
            if result.returncode:
                sys.stderr.write(result.stderr[-1200:])
                raise ValueError('host fixture failed')
            if mode in (2, 5):
                prefix = sum(((i*40503) & 65535).bit_count() for i in range(1, 65281))
                require(coverage(result.stderr.splitlines(), int(mode == 2)) == (65280, 65280, prefix, 0),
                        'unexpected counters')
            else:
                require(result.stderr.strip() == (TIMEOUT if mode == 3 else ''), 'unexpected diagnostic')
            if mode in (0, 1, 2, 5):
                calls = (0, 0) if mode in (1, 2) else (65535, 524288)
                expected = 'masks=65535 experts=524288 ready=1572864 reader_batches=%d reader_jobs=%d' % calls
                require(result.stdout.strip() == expected, 'wrong publication or job count')
            if mode == 3:
                require(result.stdout.strip() == 'fallback=27 completion=2', 'missing fallback')
        print('PASS  all 65,535 nonempty masks, 524,288 experts, 1,572,864 ready flags, fallbacks and timeout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya', type=Path)
    mode.add_argument('--log', type=Path)
    parser.add_argument('--active', type=int, choices=(0, 1))
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    if args.log:
        require(args.active is not None and not args.sanitize, 'specify the expected active state')
        with args.log.open(errors='replace') as stream:
            n, mapped, experts, late = coverage(stream, args.active)
        print(f'batches={n} eligible={mapped} eligible_experts={experts} inline_batches={args.active*mapped} '
              f'late_at_join={late}')
    else:
        require(args.active is None, 'use --active with --log only')
        run(args)


if __name__ == '__main__':
    try:
        main()
    except OSError:
        sys.exit('FAIL  cannot read local inputs or find compiler')
    except ValueError as exc:
        sys.exit('FAIL  ' + str(exc))
