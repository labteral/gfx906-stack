#!/usr/bin/env python3
"""Replay Maya's public Dev stream/event lifetime on the CPU, using a local Git object database."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from maya_cpu_offline import PIN, PUBLIC, TOOLS, require, slice_code
from maya_hip_build import build_env

MODEL = 'src/ds4/ds4_model.cu'
FLAG = 'DS4_TEST_LIFETIME214'
GATE = '#if ' + FLAG + ' == 1 && defined(__HIP_PLATFORM_AMD__)'
PATCH = HERE / 'maya-lifetime214.patch'


def between(s, start, end):
    return slice_code(s, start, end)[len(start):]


def prepare(tmp, repo, env):
    def git(*args):
        return sp.check_output(['git', *args], cwd=tmp, env=env)

    def show(path):
        return git('-C', repo, 'show', '--no-textconv', '--no-ext-diff', PIN + ':' + path)

    path = tmp / MODEL
    path.parent.mkdir(parents=True)
    path.write_bytes(show(MODEL))
    apply = ('apply', '--no-index', '--whitespace=error')
    for pilot in ('plan105', 'cache123', 'rank131'):
        git(*apply, TOOLS / ('maya-' + pilot + '.patch'))
    base = path.read_bytes()
    require(hashlib.sha256(base).hexdigest() == PUBLIC, 'wrong public model')
    git(*apply, '--check', PATCH)
    git(*apply, PATCH)
    trial = path.read_text()
    git(*apply, '--reverse', '--check', PATCH)
    git(*apply, '--reverse', PATCH)
    require(path.read_bytes() == base, 'patch did not reverse exactly')
    # Removing the three gated branches must reproduce the complete public model byte for byte.
    off, count = re.subn('^' + re.escape(GATE) + r'\n(.*?)^#endif\n',
                         lambda m: m[1].partition('#else\n')[2], trial, flags=re.M | re.S)
    require(count == 3 and off.encode() == base, 'ungated or unexpected change')
    print('PASS  public 105+123+131, exact reversal, patched SHA-256', hashlib.sha256(trial.encode()).hexdigest())
    return off, trial, show('src/ds4/ds4_cpu_prefill_state.hpp').decode()


def extract(tmp, env, cxx, base, trial, state):
    def sequences(s):
        load = slice_code(s, '        devs.resize(ids.size());', '            {   // what other programs hold on it')
        select = slice_code(load, '            CK(cudaSetDevice(d.id));', '            // the layers')
        create = load.split('                greatest = 0;\n            }\n', 1)[1]
        dtor = slice_code(s, '    ~Impl() {', '    std::vector<std::pair<void*, size_t>> host_maps;')
        drain = between(dtor, '            if (G.hred) G.hred->drain();\n', '        for (auto& G : groups) G.hred.reset();')
        release = between(dtor, '        if (rc_th.joinable()) rc_th.join();\n', '        if (!helper_keep)')
        for span in (create, drain, release):
            require(span.count(GATE) == int(s == trial), 'change outside lifecycle sites')
        markers = ['blas_th.join();', 'w->stop();', 'G.cpre->drain();', 'G.hred->drain();', 'G.hred.reset();',
                   'service.join();', 'helper_close();', 'c->io.reset();', 'rc_th.join();', 'cudaFree(p);']
        places = [dtor.index(x) for x in markers]
        require(places == sorted(places), 'teardown order changed')
        return (slice_code(s, '#define CK(call)', '\nnamespace {') +
                'bool create(Dev& d, int greatest, std::string& err) {\n' + select + create +
                '    return true;\n}\nvoid teardown(std::vector<Dev>& devs) {\n' + drain +
                '    before_release();\n' + release + '}\n')

    def preprocess(code, *flags):
        return sp.check_output([cxx, '-E', '-P', '-x', 'c++', '-std=c++20', *flags, '-'],
                               text=True, input=code, cwd=tmp, env=env)

    original, candidate = sequences(base), sequences(trial)
    amd, on = '-D__HIP_PLATFORM_AMD__=1', '-D' + FLAG + '=1'
    control = preprocess(original)
    for flags in ((), (amd,), (amd, '-D' + FLAG + '=0'), (amd, '-D' + FLAG + '=2'), (on,)):
        require(preprocess(candidate, *flags).split() == control.split(), 'off path drift')
    active = preprocess(candidate, amd, on)
    require(active != control, 'inactive pilot')
    # Keep the actual polling loop, replacing only its wall clock and sleep with deterministic virtual time.
    helper = slice_code(state, 'enum class StreamPollStatus', '}  // namespace maya::ds4')
    poll = slice_code(base, '    static StreamPollStatus poll_cuda_stream(', '    bool drain_stream_checked(')
    fields = slice_code(base, 'struct Dev {', '    unsigned* hc_cnt =') + slice_code(
        base, '    std::vector<void*> allocs;', '\n') + '\n};\n'
    code = (fields + helper + poll + slice_code(base, '    static constexpr int kExitUnknown', '\n') +
            '\nnamespace baseline {\n' + control + '}\nnamespace pilot {\n' + active + '}\n')
    require(code.count('std::chrono::steady_clock::now()') == 2 and
            code.count('std::this_thread::sleep_for') == 1, 'unexpected clock usage')
    (tmp / 'lifetime.inc').write_text(code.replace('std::chrono::steady_clock::now()', 'now214')
                                      .replace('std::this_thread::sleep_for', 'advance214'))
    print('PASS  three gated sites, five inactive configurations, real CK, create, poll, drain and teardown spans')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'clang++'))
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='lifetime214-') as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent),
                   GIT_TERMINAL_PROMPT='0', CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
        extract(tmp, env, args.cxx, *prepare(tmp, args.maya.resolve(), env))
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if args.sanitize else ['-O2']
        exe = tmp / 'sim214'
        sp.run([args.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, '-I', tmp,
                HERE / 'maya_lifetime214.cpp', '-o', exe], cwd=tmp, env=env, check=True)

        def run(*mode):
            return sp.run([exe, *mode], cwd=tmp, env=env, capture_output=True, text=True, timeout=15)

        p = run()
        require(p.returncode == 0, p.stderr)
        expected = ['ds4: lifetime214: CUDA2 event destroy failed'] * 5 + [
            'ds4: lifetime214: CUDA2 st2 destroy failed',
            'ds4: lifetime214: cannot reselect CUDA2, keeping device resources']
        require(sorted(p.stderr.splitlines()) == sorted(expected), 'unexpected diagnostics: ' + p.stderr)
        print(p.stdout, end='')
        for mode in ('select', 'main', 'side', 'stuck', 'budget'):
            p = run(mode)
            require(p.returncode == 3 and p.stderr.strip() ==
                    'ds4: lifetime214: CUDA2 stream state unknown, stopping before release (exit 3)',
                    f'{mode} did not fail before release: {p.returncode} {p.stderr}')
        print('PASS  five fail-stop paths, including a shared deadline across devices',
              '(ASan + UBSan)' if args.sanitize else '(CPU)')


if __name__ == '__main__':
    main()
