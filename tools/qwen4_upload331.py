#!/usr/bin/env python3
"""Check all orders of the three Qwen 4 upload patches and their Linux host ABI."""
from itertools import permutations
import re
import shutil
import subprocess as sp
import sys

import qwen4_diag as diag
import qwen4_issue326 as prompt
import qwen4_promote328 as adapt
import qwen4_shadow325 as shadow
import qwen4_windows322_check as writer
from qwen4_offline import require, run

GROUP = (shadow, prompt, adapt)
EXTRA = {**shadow.EXTRA, **prompt.EXTRA, **adapt.EXTRA}
SOURCES = (shadow.CACHE, prompt.SOURCE, adapt.SRC, writer.SOURCE)
LAYOUT = b'''
#include "strata/core/expert_source.hpp"
#include "strata/core/expert_cache.hpp"
extern "C" {
unsigned char source_bytes[sizeof(strata::core::FileExpertSource)];
unsigned char cache_bytes[sizeof(strata::core::ExpertCache)];
}
'''


def scope(work, data):
    for patch in GROUP:
        patch.scope(work, patch.PATCH.read_bytes())


def edit(work, patch, reverse=False):
    args = ['git', 'apply', '--no-index', '--whitespace=error']
    run(work, [*args, *(['-R'] if reverse else []), '-'],
        data=patch.PATCH.read_bytes(), stage=patch.PATCH.name)


def build(work, env, cc, flags, q4s):
    linker = shutil.which('ld.lld', path=env['PATH'])
    require(linker, 'missing ld.lld')
    args = [s for s in flags if q4s or s != '-DSTRATA_HAVE_Q4S=1']
    args += ['-DSTRATA_HAVE_DFLASH2=1', '-DSTRATA_VERSION="0.1.80"',
             '-Wno-unused-value', '-Wno-deprecated-declarations', '-Werror']

    def compile_host(src, name, data=None):
        obj = work / (name+'.o')
        sp.run([cc, *args, '-c', src, '-o', obj], cwd=work, env=env, input=data, check=True)
        return obj

    def nm(obj, option):
        return sp.check_output([cc.with_name('llvm-nm'), '-g', option, obj],
                               cwd=work, env=env, text=True)

    def layout():
        symbols = nm(compile_host('-', 'layout', LAYOUT), '-S')
        sizes = {k:int(n, 16) for n, k in re.findall(
            r'^\w+ (\w+) B (source_bytes|cache_bytes)$', symbols, re.M)}
        return sizes['source_bytes'], sizes['cache_bytes']

    def link(cache, name):
        obj = work / (name+'.o')
        sp.run([linker, '-r', '-m', 'elf_x86_64', cache, *others, '-o', obj],
               cwd=work, env=env, check=True)
        return obj

    def captures(obj, option='--undefined-only'):
        return {s.split()[-1] for s in nm(obj, option).splitlines() if '14shadow_capture' in s}

    # Keep compiler warning fixes identical on both sides.
    edit(work, diag)
    edit(work, writer)
    original = layout()
    old_cache = compile_host(shadow.CACHE, 'previous')
    for patch in GROUP:
        edit(work, patch)
    trial = layout()
    cache, *others = [compile_host(src, src.stem) for src in SOURCES]
    mixed, joined = link(old_cache, 'mixed'), link(cache, 'joined')
    caller = captures(others[-1])
    require(len(caller) == 1 and caller == captures(cache, '--defined-only'),
            'missing shadow capture call or new definition')
    require(caller == captures(mixed) and not captures(joined),
            'mixed or matching shadow capture link behaved unexpectedly')
    require(trial == (original[0]+24, original[1]), 'unexpected expert source or cache size change')
    data = joined.read_bytes()
    require(data[:6] == b'\x7fELF\x02\x01' and data[16:20] == b'\x01\x00\x3e\x00'
            and all(s in data for s in (b'ExpertCache::shadow_capture:', b'prefill: expert ring ',
                                        b'file expert read fence', b'adaptive refill event',
                                        b'hipMemcpyAsync', b'hipEventRecord')), 'incomplete Linux HIP object')
    print(f'PASS  Q4S={int(q4s)} FileExpertSource {original[0]} -> {trial[0]} bytes, '
          f'ExpertCache {trial[1]} bytes, mixed capture unresolved, matching capture resolved', flush=True)
    for patch in reversed(GROUP):
        edit(work, patch, True)
    edit(work, writer, True)
    edit(work, diag, True)


def exercise(work, env, data, cc, flags):
    def snapshot():
        return {p:p.read_bytes() for p in (work/'engine').rglob('*') if p.is_file()}

    base = snapshot()
    trial = None
    for order in permutations(GROUP):
        for patch in order:
            edit(work, patch)
        if trial is None:
            trial = snapshot()
        require(snapshot() == trial, 'patch order changed source')
        for patch in reversed(order):
            edit(work, patch, True)
        require(snapshot() == base, 'incomplete rollback')
    print('PASS  all six orders reach the same sources and reverse byte for byte', flush=True)
    if cc:
        for q4s in (True, False):
            build(work, env, cc, flags, q4s)
            require(snapshot() == base, 'compiler checks changed source')


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__, shadow.PATCH, scope, exercise, extra_blobs=EXTRA)
    except (OSError, KeyError, ValueError, sp.SubprocessError) as exc:
        sys.exit(f'FAIL  {exc}')
