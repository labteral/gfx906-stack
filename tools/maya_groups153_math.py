#!/usr/bin/env python3
"""Check grouped IQ2_XXS down on CPU with the shape guard and original Maya arithmetic.

Use --maya /path/to/local/git [--sanitize]. Check every scheduled tile and
sample whole blocks before lanes_sum. No launch selection, GPU synchronization,
shuffle reduction, device compilation or performance measurement is involved.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ne143_math import FILES, HERE, PIN, blob, function, kernel, require, slices


def prepare(work, repo):
    for path, digest in FILES.items():
        raw = blob(repo, path)
        require(hashlib.sha256(raw).hexdigest() == digest, f'unexpected {path} at {PIN}')
        (work / Path(path).name).write_bytes(raw)

    # Reuse NE143's CPU intrinsics, codebooks, serialized shared loads,
    # PAIR/lanes_sum observers and independent scalar unpacker.
    src = (work / 'ds4_iq.cu').read_text()
    common = slices(src, (work / 'ds4_iq.cuh').read_text(), (work / 'ggml-common.h').read_text())
    (work / 'kernels.inc').write_text(common[:common.index('template <int T, int NE,')])
    cpp = (HERE / 'maya_ne143_math.cpp').read_text()
    shim = cpp[:cpp.index('constexpr int embd =')]
    (work / 'shim.inc').write_text(shim + function(cpp, 'template<int T>\nstatic float scalar_dot('))

    # Both instantiations share this body. The exhaustive schedule pass
    # stops after checking the row, before any activation or weight reads.
    subprocess.run(['git', 'apply', '--no-index', '-p3', '--whitespace=error', HERE / 'maya-groups153.patch'],
                   cwd=work, check=True)
    body = kernel((work / 'ds4_iq.cu').read_text(), 'down_kernel')
    require('if constexpr (T == kIQ2_XXS && PS && PAIR)' in body, 'missing fixed dimensions')
    raw = function(src, '__global__ void __launch_bounds__(kThreads) down_kernel(')
    arithmetic = raw[raw.index('const uint8_t* d = blob +'):]
    for marker, hook in (
        ('if (!group(a, grp, blob, m0, m1))', 'visit(PS, grp, bx);'),
        ('load_tab_k<T, CT>(tab);', '++probe.loads;'),
        ('for (Dim threadIdx{};', 'std::fill_n(es, NE, poison);'),
        ('const uint8_t* d = blob +', 'if (!batch(a, grp, bx, blob, mm, ne, es, row, lane)) continue;'),
    ):
        require(body.count(marker) == 1, 'unexpected down_kernel marker ' + marker)
        pos = body.index(marker)
        indent = body[body.rfind('\n', 0, pos) + 1:pos]
        body = body.replace(marker, hook + '\n' + indent + marker)
    require(body.endswith(arithmetic), 'down arithmetic changed')
    (work / 'down.inc').write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path, help='local Maya Git repository containing ' + PIN)
    parser.add_argument('--sanitize', action='store_true', help='enable ASan and UBSan')
    opt = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-groups153-') as directory:
        work = Path(directory).resolve()
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', GIT_OPTIONAL_LOCKS='0', TMPDIR=str(work),
                          CLANG_MODULE_CACHE_PATH=str(work / 'cache'))
        prepare(work, opt.maya.resolve())
        cxx = shlex.split(os.environ.get('CXX', 'c++'))
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if opt.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        subprocess.run([*cxx, *flags, '-I', work, HERE / 'maya_groups153_math.cpp', '-o', 'cpu'],
                       cwd=work, check=True)
        subprocess.run([work / 'cpu'], cwd=work, check=True)


if __name__ == '__main__':
    main()
