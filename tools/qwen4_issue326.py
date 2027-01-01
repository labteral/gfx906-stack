#!/usr/bin/env python3
"""Replay rejected prefill expert copies with Strata's actual issuer and host staging ring.

Optional native settings: CXX, ISSUE326_ROUNDS, ISSUE326_ATOMIC_WAIT=1 (C++20),
ISSUE326_SANITIZE=thread or address,undefined.
"""
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_diag as diag
from qwen4_offline import between, require, run

PATCH = Path(__file__).with_suffix('.patch')
DIR = Path('engine/src/prefill')
SOURCE = DIR / 'prefill.cpp'
EXTRA = {
    SOURCE: 'aec3466cc16694b96c3a352f229812e3dd566fda',
    DIR / 'per_device_cache.hpp': '158a2b23d4c1eaaa1b3b40544234e60d5fcf1393',
    DIR / 'mmq_resident_sort.hpp': '3ea0f3e61919a5a213e465d730d0af9259c86351',
    DIR / 'wmma_gemm.h': 'c54b22c4abb425f90fa25d60dada0b8f579b0731',
}


def scope(work, data):
    stat = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='prefill patch scope')
    require(stat.decode().splitlines() == [f'137\t55\t{SOURCE}'], 'unexpected prefill patch scope')
    print('PASS  prefill source only')


def build(work, env, cc, flags):
    dest = work / 'prefill.o'
    sp.run([cc, *flags, '-DSTRATA_HAVE_DFLASH2=1', '-Wno-unused-value', '-Wno-deprecated-declarations',
            '-Werror', '-c', SOURCE, '-o', dest], cwd=work, env=env, check=True)
    obj = dest.read_bytes()
    require(obj[:6] == b'\x7fELF\x02\x01' and obj[16:20] == b'\x01\x00\x3e\x00'
            and all(s in obj for s in (b'prefill: expert ring ', b'hipMemcpyAsync', b'hipEventRecord',
                                        b'host buffer fence', b'routed copy query')), 'wrong HIP object')
    print('PASS  full Linux x86-64 prefill.o with HIP')


def replay(work, env, source, trial):
    compiler = shutil.which(os.environ.get('CXX', 'c++'), path=env['PATH'])
    require(compiler, 'native C++ compiler required')
    rounds = int(os.environ.get('ISSUE326_ROUNDS', '1'))
    require(1 <= rounds <= 100, 'expected 1 to 100 rounds')
    sanitizer = os.environ.get('ISSUE326_SANITIZE', '')
    require(sanitizer in ('', 'thread', 'address,undefined'), 'unexpected sanitizer')
    options = ['-O2'] if not sanitizer else ['-O1', '-g', '-fno-omit-frame-pointer',
                                             '-fsanitize=' + sanitizer, '-fno-sanitize-recover=all']
    prefix = 'struct ExpertCopyFailure {' if trial else 'struct Stager {'
    (work / 'stager.inc').write_text(between(source, prefix, '// multi-GPU: the peer GPU'))
    issuer = between(source, '        struct StagerDone {', '        auto pf_ready =')
    start = '        if (threaded_issue) {\n            issuer = std::thread'
    require(issuer.count(start) == 1, 'issuer start')
    (work / 'issuer.inc').write_text(issuer.replace(start, '#include "route.inc"\n' + start))
    (work / 'route.inc').write_text('if (rs_on && dropped) rs_gate.publish(0, route.data());\n')
    (work / 'release.inc').write_text(between(source, '                            auto release_to =',
                                             '                            for (size_t j = 0; j < order.size();'))
    if trial:
        (work / 'finish.inc').write_text(between(source, '            if (!lm_experts(l, Sn))',
                                                '\n        }'))
        (work / 'healthy.inc').write_text(between(source, '    if (m.expert_copy_failed)', '\n'))
    join = between(source, '        if (issuer.joinable()) {\n            issuer.join();',
                   '            stats_.ms_experts_host += iss_ms;')
    (work / 'join.inc').write_text(join + '        }\n')
    exe = work / 'issue'
    atomic = os.environ.get('ISSUE326_ATOMIC_WAIT', '0')
    require(atomic in ('0', '1'), 'bad atomic wait selection')
    standard = ['-std=c++20', '-DSTRATA_ATOMIC_WAIT=1'] if atomic == '1' else ['-std=c++17']
    sp.run([compiler, *standard, '-pthread', '-Wall', '-Wextra', '-Werror', *options, '-I.', '-Iengine/include',
            '-DSTRATA_HAVE_Q4S=1', f'-DTRIAL={int(trial)}', PATCH.with_suffix('.cpp').resolve(), '-o', exe],
           cwd=work, env=env, check=True)
    modes = {
        'inline': {'STRATA_PREFILL_ISSUER': '0'},
        'threaded': {},
        'sparse': {'STRATA_PREFILL_COPY_EVENT_EVERY': '3'},
        'routed': {'STRATA_PREFILL_ROUTED_STREAM': '1', 'STRATA_PREFILL_ROUTED_STREAM_DEPTH': '1'},
    }
    for mode, settings in modes.items():
        result = sp.run([exe, str(rounds)], cwd=work, env={**env, 'STRATA_STAGER_RING': '2', **settings},
                        capture_output=True, text=True, timeout=15 + rounds)
        require(result.returncode == 0, f'{mode} trial={trial} status {result.returncode} {result.stderr[-700:]}')
        print(result.stdout.strip(), mode)


def exercise(work, env, data, cc, flags):
    def apply(delta, *args):
        run(work, ['git', 'apply', '--no-index', '--whitespace=error', *args, '-'],
            data=delta, stage='prefill patch')

    before = (work / SOURCE).read_bytes()
    apply(data)
    after = (work / SOURCE).read_bytes()
    for api, count in ((b'cudaMemcpyAsync(m.stage_dev[sl]', 12), (b'cudaEventRecord(m.copied[', 6),
                       (b'cudaEventRecord(m.used[', 15)):
        require(before.count(api) == count and after.count(b'check_expert_copy(' + api) == count,
                f'unchecked slot operation {api}')
    require(after.index(b'std::atomic<size_t> a_rec') < after.index(b'struct IssuerJoin')
            < after.index(b'issuer = std::thread'), 'captured state must outlive the join')
    require(after.count(b'check_issuer();') == 4 and after.count(b'return failure.report(m, err);') == 2,
            'missing error propagation')
    require(after.count(b'if (m.expert_copy_failed)') == 2 and
            after.count(b'if (ncs > 1 && m.stage_live[sl]) wait_copied') == 1,
            'missing failed-engine or skipped-slot guard')
    if cc:
        apply(diag.PATCH.read_bytes())
        build(work, env, cc, flags)
        apply(diag.PATCH.read_bytes(), '-R')
        require((work / SOURCE).read_bytes() == after, 'compiler patch changed the ring')
    apply(data, '-R')
    require((work / SOURCE).read_bytes() == before, 'prefill patch reversal')
    print('PASS  pinned Strata through 0067, byte-exact rollback')
    replay(work, env, before.decode(), False)
    replay(work, env, after.decode(), True)


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__, PATCH, scope, exercise, extra_blobs=EXTRA)
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit(f'FAIL  {exc}')
