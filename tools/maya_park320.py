#!/usr/bin/env python3
"""Check an adaptive worker gate inside a temporary Maya CPU fixture only."""
import argparse
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

import maya_workers317_check as observer
from maya_bands313 import fixture
from maya_cpu_offline import TOOLS, require
from maya_pair179 import native_build
from maya_share253 import modified
from maya_workers317 import parse


def inject(root, native):
    fixture(root, native)
    # The source checker has already restored both upstream files. Only
    # change the fixture's copy. Keep the queue and completion code intact.
    inc = root / 'pool.inc'
    text = inc.read_text()
    text = modified(text, '    explicit Pool(', '''    park320::Gate gate320;
    bool observed320(unsigned n, bool quiet) const {
        if (probe317_.failed || probe317_.active || probe317_.batches != n) return false;
        if (quiet) for (int i=park320::reduced; i<park320::width; ++i)
            if (probe317_.visits[i].jobs) return false;
        return true;
    }
    explicit Pool(''')
    text = modified(text, '[this] { loop(); }', '[this, i] { loop(i); }')
    text = modified(text, 'void loop() {', 'void loop(int index320) {')
    text = modified(text, '            work(g);', '            if (gate320.enter(index320)) work(g);')
    text = modified(text, 'quit_.store(true);', 'quit_.store(true);\n        gate320.set(false);')
    inc.write_text(text)
    # Reference and trial need separate persistent pools across the whole run.
    source = (TOOLS / 'maya_bands313.cpp').read_text().split('int main(', 1)[0]
    source = modified(source, 'void compare(Pool& pool,', 'void compare(Pool& stock, Pool& candidate,')
    source = modified(source, 'auto run=[&](auto& m)', 'auto run=[&](auto& m, Pool& pool)')
    source = modified(source, 'run(a);\n        run(b);', 'run(a,stock);\n        run(b,candidate);')
    (root / 'fixture320.inc').write_text(source)
    shutil.copyfile(TOOLS / 'maya_park320.hpp', root / 'maya_park320.hpp')


def run(root, opt):
    env = observer.hip.build_env(root)
    env['GIT_CEILING_DIRECTORIES'] = str(root)
    observer.check_source(root, opt, env)
    inject(root, bool(opt.native))
    source = TOOLS / 'maya_park320.cpp'
    if opt.native:
        exe = native_build(root, opt.native, env, source)
    else:
        flags = ['-O1', '-fsanitize=' + opt.sanitize, '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        exe = root / 'park320'
        sp.run([opt.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', '-pthread', *flags, '-I', root,
                source, '-o', exe], cwd=root, env=env, check=True, timeout=180)
    settings = {**env, observer.FLAG: '1', 'DS4_CPU_FLOW': '1', 'DS4_CPU_FLOW_CHECK': '1'}
    proc = sp.run([exe], cwd=root, env=settings, capture_output=True, text=True, timeout=300)
    require(not proc.returncode, f'gate check failed {proc.returncode}\n{proc.stderr[-1300:]}')
    summary, _ = parse(proc.stderr.splitlines())
    require(summary.batches == 32, 'missing or duplicated worker observations')
    print(proc.stdout, end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--native', type=Path, help='local pinned llama.cpp repository')
    mode.add_argument('--sanitize', choices=('address,undefined', 'thread'))
    parser.add_argument('--cxx', default='c++')
    opt = parser.parse_args()
    opt.inputs = None
    with tempfile.TemporaryDirectory(prefix='park320-') as name:
        run(Path(name).resolve(), opt)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as error:
        sys.exit(f'FAIL  {error}')
