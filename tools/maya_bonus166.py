#!/usr/bin/env python3
"""Check the sampled bonus row offline or count eligible windows in one diagnostic log."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require
from maya_cpu_offline import public_tree
from maya_hip_build import build_env

HERE = Path(__file__).resolve().parent
PATCH = HERE / 'maya-bonus166.patch'
SAMPLER = 'c9a6c75b3015a57536f8947ddef3a417f9b5d3db5510e2c30656e977b211cb8f'
API = '3534a87e97171d3df323a95276ce4215e09ae28b8dff3c608750d2c09684f0ad'


def coverage(lines, active):
    counts = [0, 0]
    for line in lines:
        if 'ds4: bonus166' in line:
            m = re.fullmatch(r'ds4: bonus166 on=([01]) full=([01])', line.rstrip('\n'))
            require(m and int(m[1]) == active, 'malformed or unexpected sampler marker')
            counts[int(m[2])] += 1
    require(sum(counts) > 0, 'no qualified sampled windows')
    return sum(counts), counts[1]


def select(src, begin, end):
    start = src.index(begin)
    return src[start:src.index(end, start)]


def fixture(tmp, root, model, changed):
    source = (root / 'src/kernels/cuda/sampler.cu').read_bytes()
    api = (root / 'include/maya/kernels/sampler.hpp').read_bytes()
    require(hashlib.sha256(source).hexdigest() == SAMPLER and hashlib.sha256(api).hexdigest() == API,
            'unrecognized sampler')
    text = source.decode()
    philox = select(text, '__device__ __forceinline__ uint32_t philox4x32_round', '// `count_in_history`')
    keys = select(text, 'constexpr uint64_t kSpecDraftKey', '// one block of 1024')
    (tmp / 'draw166.inc').write_text(philox.replace('__device__ __forceinline__ ', 'inline ') + keys)
    chain = select(text, '    if (threadIdx.x != 0) return;', '\n}\n\n}  // namespace')
    require(chain.count('if (qd <= 0.0)') == 1 and chain.count('kSpecResidKey') == 1, 'changed sampling paths')
    (tmp / 'sample166.inc').write_text(chain)
    row = select(model, '    int sample_row(int row,', '\n    // [y, drafts]')
    (tmp / 'row166.inc').write_text(row)
    def dispatch(src):
        return select(src[src.index('    bool verify(int y,'):], '            const bool own = drafts_q',
                      '\n        }\n        if (lp_k >= 0)')
    before, after = dispatch(model), dispatch(changed)
    require(changed.replace(after, '') == model.replace(before, ''), 'changes outside sampled verification')
    (tmp / 'original166.inc').write_text(before)
    (tmp / 'trial166.inc').write_text(after)


def verify(opt, tmp):
    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent),
               CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
    root = tmp / 'maya'
    path, _ = public_tree(tmp, opt.maya.resolve(), env, True)
    source = path.read_bytes()
    patch = ['git', 'apply', '--no-index', '--whitespace=error-all']
    sp.run([*patch, PATCH], cwd=root, env=env, check=True)
    fixture(tmp, root, source.decode(), path.read_text())
    sp.run([*patch, '-R', PATCH], cwd=root, env=env, check=True)
    require(source == path.read_bytes(), 'patch reversal changed source')
    cxx = shutil.which(opt.cxx) or opt.cxx
    flags = ['-std=c++17', '-fno-fast-math', '-ffp-contract=off', '-O2', '-Wall', '-Wextra', '-Werror']
    if opt.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = tmp / 'sample'
    sp.run([cxx, *flags, '-I', root / 'include', '-I', tmp, HERE / 'maya_bonus166.cpp', '-o', exe],
           env=env, cwd=tmp, check=True)
    for setting, observe, n in [(None, '1', 208), ('', '1', 208), ('11', '1', 208),
                                ('0', '1', 12480), ('1', '1', 12480), ('1', '0', 208), ('1', '11', 208)]:
        run_env = dict(env, DS4_TEST_BONUS166_AUDIT=observe)
        if setting is not None:
            run_env['DS4_TEST_BONUS166'] = setting
        on = int(setting == '1')
        trial = sp.run([exe, str(on), str(n)], env=run_env, cwd=tmp, text=True, capture_output=True)
        if trial.returncode:
            print(trial.stderr[-700:], file=sys.stderr)
            trial.check_returncode()
        m = re.fullmatch(r'cases=(\d+) eligible=(\d+) full=(\d+) on=([01])\n', trial.stdout)
        require(m and int(m[1]) == n and int(m[4]) == on and 0 < int(m[3]) < int(m[2]), 'case totals')
        # One of the 13 guarded cases per 52-window group fails the peer check before readback.
        if observe == '1':
            require(coverage(trial.stderr.splitlines(), on) == (int(m[2]) - n//52, int(m[3])),
                    'incomplete marker coverage')
        else:
            require(not trial.stderr, 'unexpected instrumentation')
        if n == 12480:
            print('PASS  ' + trial.stdout.rstrip())
    print('PASS  sampled dispatch, ordinary and residual draws, single readback, fallback and reversal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya', type=Path, help='local Git repository with the pinned Maya commit')
    mode.add_argument('--log', type=Path, help='one diagnostic session with warmup excluded')
    parser.add_argument('--active', type=int, choices=[0, 1], help='expected runtime switch in the log')
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    require((opt.active is not None) == bool(opt.log) and (opt.maya or not opt.sanitize),
            '--log needs --active, --sanitize needs --maya')
    if opt.log:
        with opt.log.open() as stream:
            count, full = coverage(stream, opt.active)
        print(f'eligible={count} full={full} rejected={count-full} on={opt.active}')
    else:
        with tempfile.TemporaryDirectory(prefix='bonus166-') as name:
            verify(opt, Path(name).resolve())


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as err:
        sys.exit(f'FAIL  {err}')
