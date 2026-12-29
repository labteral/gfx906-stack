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


def coverage(lines, active, label='bonus166'):
    require(label in ('bonus166', 'point167'), 'unknown sampler variant')
    counts = [0, 0]
    for line in lines:
        if 'ds4: bonus166' in line or 'ds4: point167' in line:
            m = re.fullmatch(r'ds4: ' + label + r' on=([01]) full=([01])', line.rstrip('\n'))
            require(m and int(m[1]) == active, 'malformed or unexpected sampler marker')
            counts[int(m[2])] += 1
    require(sum(counts) > 0, 'no qualified sampled windows')
    return sum(counts), counts[1]


def select(src, begin, end):
    start = src.index(begin)
    return src[start:src.index(end, start)]


def point_fixture(tmp, source, api):
    (tmp / 'point167.hpp').write_bytes(api)
    chain = select(source, '    if (threadIdx.x != 0) return;', '\n}\n\n#if defined(DS4_TEST_POINT167)')
    require(chain.count('if (qd <= 0.0)') == 1 and chain.count('kSpecResidKey') == 1 and
            'if (MODE == 0 || (POINT && t == 5))' in chain, 'unexpected point sampling chain')
    (tmp / 'sample167.inc').write_text(chain)
    kernel = select(source, 'point167_kernel(const float*', '\n#endif')
    launch = select(source, 'void sample_point167(const float*', '\n#endif')
    geometry = 'point167_kernel<<<6, 1024, 0, (cudaStream_t) stream>>>'
    require(launch.count(geometry) == 1 and kernel.count('sampler_body167<2, true>') == 1, 'launch shape')
    loop = 'for (row167 = 0; row167 < 6; ++row167) point167_kernel'
    (tmp / 'launch167.inc').write_text('void ' + kernel + '\n' + launch.replace(geometry, loop) + '\n')


def fixture(tmp, source, api, model, changed):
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
    cu = root / 'src/kernels/cuda/sampler.cu'
    header = root / 'include/maya/kernels/sampler.hpp'
    sampler, api = cu.read_bytes(), header.read_bytes()
    label = 'point167' if opt.point167 else 'bonus166'
    overlay = HERE / 'maya-point167.patch' if opt.point167 else PATCH
    patch = ['git', 'apply', '--no-index', '--whitespace=error-all']
    sp.run([*patch, overlay], cwd=root, env=env, check=True)
    if opt.point167:
        point_fixture(tmp, cu.read_text(), header.read_bytes())
    else:
        require((cu.read_bytes(), header.read_bytes()) == (sampler, api), 'unexpected sampler or API change')
    fixture(tmp, sampler, api, source.decode(), path.read_text())
    sp.run([*patch, '-R', overlay], cwd=root, env=env, check=True)
    require((path.read_bytes(), cu.read_bytes(), header.read_bytes()) == (source, sampler, api),
            'patch reversal changed source')
    cxx = shutil.which(opt.cxx) or opt.cxx
    flags = ['-std=c++17', '-fno-fast-math', '-ffp-contract=off', '-O2', '-Wall', '-Wextra', '-Werror']
    if opt.point167:
        flags += ['-DCHECK_POINT167=1']
    if opt.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = tmp / 'sample'
    sp.run([cxx, *flags, '-I', root / 'include', '-I', tmp, HERE / 'maya_bonus166.cpp', '-o', exe],
           env=env, cwd=tmp, check=True)
    for setting, observe, n in [(None, '1', 208), ('', '1', 208), ('11', '1', 208),
                                ('0', '1', 12480), ('1', '1', 12480), ('1', '0', 208), ('1', '11', 208)]:
        switch = 'DS4_TEST_' + label.upper()
        run_env = {**env, switch + '_AUDIT': observe}
        if setting is not None:
            run_env[switch] = setting
        on = int(setting == '1')
        trial = sp.run([exe, str(on), str(n)], env=run_env, cwd=tmp, text=True, capture_output=True)
        if trial.returncode:
            print(trial.stderr[-700:], file=sys.stderr)
            trial.check_returncode()
        m = re.fullmatch(r'cases=(\d+) eligible=(\d+) full=(\d+) on=([01])\n', trial.stdout)
        require(m and int(m[1]) == n and int(m[4]) == on and 0 < int(m[3]) < int(m[2]), 'case totals')
        # One of the 13 guarded cases per 52-window group fails the peer check before readback.
        if observe == '1':
            require(coverage(trial.stderr.splitlines(), on, label) == (int(m[2]) - n//52, int(m[3])),
                    'incomplete marker coverage')
        else:
            require(not trial.stderr, 'unexpected instrumentation')
        if n == 12480:
            print('PASS  ' + trial.stdout.rstrip())
    print('PASS ', label, 'sampling, input transfers, ordinary and residual draws, single readback, fallback and reversal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya', type=Path, help='local Git repository with the pinned Maya commit')
    mode.add_argument('--log', type=Path, help='one diagnostic session with warmup excluded')
    parser.add_argument('--active', type=int, choices=[0, 1], help='expected runtime switch in the log')
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--point167', action='store_true', help='check the independent by-value sampler overlay')
    opt = parser.parse_args()
    require((opt.active is not None) == bool(opt.log) and (opt.maya or not opt.sanitize),
            '--log needs --active, --sanitize needs --maya')
    if opt.log:
        with opt.log.open() as stream:
            count, full = coverage(stream, opt.active, 'point167' if opt.point167 else 'bonus166')
        print(f'eligible={count} full={full} rejected={count-full} on={opt.active}')
    else:
        with tempfile.TemporaryDirectory(prefix='bonus166-') as name:
            verify(opt, Path(name).resolve())


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as err:
        sys.exit(f'FAIL  {err}')
