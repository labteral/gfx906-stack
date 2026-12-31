#!/usr/bin/env python3
"""Check optional wait timing on pinned Strata sources and Linux x86-64 objects."""
from pathlib import Path
import shutil
import subprocess as sp
import sys

import qwen4_diag as diag
from qwen4_offline import require, run
from qwen4_wait316 import parse, verify_profile

PATCH = Path(__file__).with_name('qwen4_wait316.patch')
HEADER = PATCH.with_suffix('.hpp')
FLAG = 'STRATA_TEST_WAIT316'
GUARD = f'#if defined(STRATA_HIP_GFX906) && defined({FLAG}) && {FLAG} == 1'.encode()


def check_patch(work, data):
    stats = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='patch scope')
    require(stats.split()[1:] == [b'0', str(diag.VERIFY).encode()], 'unexpected edit or deletion')
    depth = gates = 0
    for line in data.splitlines():
        if line.startswith(b'+') and not line.startswith(b'+++'):
            code = line[1:]
            if not depth:
                require(code == GUARD, 'addition outside the opt-in gate')
                gates += 1
            if code.startswith(b'#if'):
                depth += 1
            elif code == b'#endif':
                depth -= 1
        else:
            require(depth == 0, 'gated original code')
    require(not depth and gates == 8, 'expected eight scoped insertions')
    print('PASS  gated host-only insertions in verify.cpp')


def replay(work, env, text):
    """Run the pinned profiler functions on exactly the observer fixture's stamps."""
    compiler = shutil.which('c++', path=env['PATH'])
    if not compiler:
        print('SKIP  pinned profiler replay needs a native C++ compiler')
        return

    def function(signature):
        begin = text.index(signature)
        return text[begin:text.index('\n}', begin) + 2] + '\n'

    header = (work / diag.INCLUDE / 'core/verify.hpp').read_text()
    members = header[header.index('static constexpr int kProfPer'):header.index('bool rs_on_')]
    geometry = (work / diag.INCLUDE / 'core/geometry.hpp').read_text()
    start = geometry.index('inline bool is_qsa_layer(')
    definitions = '''
#include <array>
#include <vector>
#include <string>
namespace strata::kernels { inline constexpr int kVerifyLongT = 64; }
struct ModelGeometry { int64_t n_layers = 40, qsa_interval = 4; };
''' + geometry[start:geometry.index('\n}', start) + 2] + '''
struct Verifier {
    ModelGeometry model;
    const ModelGeometry* g_ = &model;
    int64_t lb_ = 0, le_ = 40;
    int last_t_ = 0;
    Verifier() { prof_on_ = true; }
    void accumulate_profile(const unsigned long long*);
    void accumulate_profile_inner(const unsigned long long*);
    std::string profile_by_t_report();
''' + members + '};\n'
    for sig in ('void Verifier::accumulate_profile(', 'void Verifier::accumulate_profile_inner(',
                'std::string Verifier::profile_by_t_report('):
        definitions += function(sig)
    (work / 'profile.inc').write_text(definitions)
    fixture = HEADER.with_name('qwen4_wait316_test.cpp').resolve()
    exe = work / 'replay'
    sp.run([compiler, '-I.', '-std=c++17', '-DWAIT316_STRATA', fixture, '-o', exe],
           cwd=work, env=env, check=True)
    for path in ('host', 'hits'):
        p = sp.run([exe, path, '25000'], cwd=work, env={**env, FLAG: '1'},
                   text=True, capture_output=True, check=True)
        _, rows = parse(p.stderr.splitlines())
        require(len(rows) == 160, 'profiler fixture coverage')
        verify_profile(p.stdout.splitlines(), rows)
    print('PASS  original Strata profile accumulation and width report, 320 synthetic layer visits')


def check_source(work, env, data, cc, flags):
    target = work / diag.VERIFY
    header = target.with_name(HEADER.name)
    original = target.read_bytes()
    replay(work, env, original.decode())

    def apply(path, reverse=False):
        run(work, ['git', 'apply', '--no-index', '--whitespace=error', *(['-R'] if reverse else []), '-'],
            data=data if path == PATCH else path.read_bytes(), stage=path.name)

    def build(label, *options):
        dest = work / (label + '.o')
        args = [cc, *flags, '-Wno-unused-value', '-Wno-deprecated-declarations', '-Werror=format',
                '-Werror=inconsistent-missing-override', *options, '-c', diag.VERIFY, '-o', dest]
        log = sp.run(args, cwd=work, env=env, stderr=sp.PIPE, text=True)
        require(not log.returncode and not log.stderr.strip(), f'{label} build failed\n{log.stderr}')
        obj = dest.read_bytes()
        require(obj[:6] == b'\x7fELF\x02\x01' and obj[16:20] == b'\x01\x00\x3e\x00', 'wrong host object')
        require((b'wait316_begin' in obj) == (label == 'enabled'), 'unexpected timing strings')
        return obj

    apply(PATCH)
    apply(PATCH, True)
    require(target.read_bytes() == original, 'standalone rollback')
    apply(diag.PATCH)
    fixed = target.read_bytes()
    if cc:
        base = build('control')
    apply(PATCH)
    if cc:
        # Keep the header absent for both disabled builds.
        require(base == build('omitted') == build('zero', f'-D{FLAG}=0'), 'disabled object changed')
        header.write_bytes(HEADER.read_bytes())
        require(build('enabled', f'-D{FLAG}=1') != base, 'observer missing')
        header.unlink()
        print('PASS  full Linux x86-64 verifier, identical omitted and zero controls, enabled observer')
    apply(PATCH, True)
    require(target.read_bytes() == fixed, 'observer rollback over diagnostics')
    apply(diag.PATCH, True)
    require(target.read_bytes() == original, 'original verifier changed')
    print('PASS  pinned Strata through 0067, with and without diagnostics, exact rollback')


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__, PATCH, check_patch, check_source)
    except (OSError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f'FAIL  {exc}')
