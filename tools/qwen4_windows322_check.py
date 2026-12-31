#!/usr/bin/env python3
"""Exercise Strata's --window-hashes writer and inject copy, output and close failures on CPU."""
from pathlib import Path
import shutil
import subprocess as sp
import sys

import qwen4_diag as diag
from qwen4_offline import between, replace, require, run

PATCH = Path(__file__).with_name('qwen4_windows322.patch')
SOURCE = Path('engine/src/program/generate.cpp')
EXTRA = {
    SOURCE: '49f8d5b56e0ac31b911282872e58dddaefad0d1d',
    SOURCE.with_name('prefill_yield.hpp'): 'a82290b9ba5715e395f0bdcafa606f9e9727546e',
    Path('engine/src/comm/split_dflash2.hpp'): '4229332f1d0ec9a93a5829e9dfe5c754f8d7e713',
}


def scope(work, data):
    stats = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='patch scope')
    require(stats == f'22\t6\t{SOURCE}\n'.encode() and data.count(b'\n@@ ') == 3, 'unexpected patch scope')
    print('PASS  CLI help, window writer and close in generate.cpp')


def snippet(source):
    text = source.decode()
    rows = between(text, '            if (hashes != nullptr) {   // FNV-1a', '            if (!follow.empty()) {')
    close = between(text[text.index(rows) + len(rows):], '        if (hashes != nullptr',
                    '        if (spec_trace != nullptr) std::fclose(spec_trace);')
    # Inject errors in the file operations alone. Keep diagnostics on stderr.
    rows = replace(rows, 'std::fprintf(hashes,', 'print_row(hashes,', 3)
    return ('for (int rounds = 0; rounds < 3; ++rounds) {\n'
            '    const int T = rounds == 0 ? 1 : 4;\n'
            '    const int p = rounds == 0 ? 2047 : 2048 + (rounds - 1) * 2;\n'
            '    ver.next(rounds);\n' + rows + '}\n' + close).replace(
                'std::fclose(hashes)', 'close_file(hashes)').replace('std::ferror(hashes)', 'file_error(hashes)')


def exercise(work, env, data, cc, flags):
    target = work / SOURCE
    original = target.read_bytes()
    run(work, ['git', 'apply', '--no-index', '--whitespace=error', '-'], data=data, stage='apply writer check')
    patched = target.read_bytes()
    if cc:
        run(work, ['git', 'apply', '--no-index', '-'], data=diag.PATCH.read_bytes(), stage='diagnostics')
        dest = work / 'generate.o'
        args = [cc, *flags, '-DSTRATA_HAVE_DFLASH2=1', '-DSTRATA_VERSION="0.1.80"',
                '-Wno-unused-value', '-Wno-deprecated-declarations', '-Werror', '-c', SOURCE, '-o', dest]
        sp.run(args, cwd=work, env=env, check=True)
        obj = dest.read_bytes()
        require(obj[:6] == b'\x7fELF\x02\x01' and obj[16:20] == b'\x01\x00\x3e\x00'
                and all(s in obj for s in (b'hipMemcpy\0', b'residual copy failed at window',
                                           b'window hash write failed', b'window hash close failed')),
                'missing HIP writer or wrong host object')
        run(work, ['git', 'apply', '--no-index', '-R', '-'], data=diag.PATCH.read_bytes(), stage='undo diagnostics')
        print('PASS  full Linux x86-64 generate.o with HIP and all three error paths')
    run(work, ['git', 'apply', '--no-index', '-R', '-'], data=data, stage='reverse writer check')
    require(target.read_bytes() == original, 'writer rollback')
    print('PASS  Strata through 0067, exact rollback')
    compiler = shutil.which('c++', path=env['PATH'])
    if not compiler:
        print('SKIP  a native C++ compiler is needed for fault injection')
        return
    for name, source in [('before', original), ('after', patched)]:
        (work / f'{name}.inc').write_text(snippet(source))
    exe = work / 'writer'
    fixture = PATCH.with_name('qwen4_windows322_test.cpp').resolve()
    sp.run([compiler, '-I.', '-Igeo', '-Iengine/include', '-std=c++17', '-Wall', '-Wextra', '-Werror',
            '-O2', fixture, '-o', exe],
           cwd=work, env=env, check=True)
    result = sp.run([exe], cwd=work, env=env, text=True, capture_output=True)
    require(result.returncode == 0, 'fault injection failed\n' + result.stderr)
    require(result.stderr.count('residual copy failed at window 2') == 1
            and result.stderr.count('window hash write failed at window 2') == 4
            and result.stderr.count('window hash close failed') == 1, 'wrong diagnostic')
    print(result.stdout.strip())


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__, PATCH, scope, exercise, extra_blobs=EXTRA)
    except (OSError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f'FAIL  {exc}')
