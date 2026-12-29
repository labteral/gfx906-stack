"""Cross-check full Maya translation units without a GPU, system installs or serving.

The default mode validates the public manifest. --inputs uses existing public
archives. --fetch explicitly requests only the nine pinned build inputs.
"""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request

from maya_anchor135 import HERE, require
from maya_cpu_offline import LLAMA, public_tree, unpack
from maya_q6_isa import OUT, check, pairs, read_asm

INPUTS = HERE / 'maya_hip_inputs.csv'
PATCHES = ['maya-anchor135', 'maya-pair136', 'maya_cpu_hblock',
           'maya-vote138', 'maya_iq1_single', 'maya-q6-140']
DEVICE = 'opt/rocm-7.2.4/lib/llvm/lib/clang/22/lib/amdgcn/bitcode'
HOSTS = {'deb.debian.org', 'repo.radeon.com', 'raw.githubusercontent.com'}


def manifest():
    with INPUTS.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({r['file'] for r in rows}) == 9, 'input count')
    for r in rows:
        url = urllib.parse.urlsplit(r['url'])
        require(url.scheme == 'https' and url.netloc in HOSTS and not url.query, 'unexpected source')
        require(re.fullmatch(r'[A-Za-z0-9._+~-]+', r['file']) and r['file'] not in ('.', '..'), 'input name')
        require(0 < int(r['bytes']) < 4000000 and re.fullmatch('[a-f0-9]{64}', r['sha256']), 'input digest')
    return rows


def headers(tmp, folder, env):
    sysroot = tmp / 'headers'
    for row in manifest():
        name, size = row['file'], int(row['bytes'])
        if folder:
            with (folder / name).open('rb') as f:
                data = f.read(size + 1)
        else:
            with urllib.request.urlopen(row['url'], timeout=45) as f:
                data = f.read(size + 1)
        require(len(data) == size and hashlib.sha256(data).hexdigest() == row['sha256'], f'wrong input {name}')
        if name == '__clang_hip_libdevice_declares.h':
            (sysroot / 'clang-hip').mkdir(parents=True)
            (sysroot / 'clang-hip' / name).write_bytes(data)
            continue
        deb = tmp / name
        deb.write_bytes(data)
        # Extract regular headers and bitcode, never package scripts or symlinks.
        names = sp.check_output(['ar', 't', deb], env=env, text=True).splitlines()
        payload, = [n for n in names if n in ('data.tar.xz', 'data.tar.gz')]
        content = sp.check_output(['ar', 'p', deb, payload], env=env)
        with tarfile.open(fileobj=io.BytesIO(content)) as archive:
            for member in archive:
                path = Path(member.name)
                if not member.isfile() or path.is_absolute() or '..' in path.parts:
                    continue
                if not any(path.is_relative_to(prefix) for prefix in
                           ('usr/include', 'opt/rocm-7.2.4/include', DEVICE)):
                    continue
                dest = sysroot / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src:
                    dest.write_bytes(src.read())
    require((sysroot / DEVICE / 'ockl.bc').is_file(), 'missing ROCm device bitcode')
    return sysroot


def build_env(tmp):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GIT_', 'MAYA_', 'DS4_', 'HIP_', 'ROCM_', 'CPLUS_INCLUDE_', 'CPATH'))}
    env.update(TMPDIR=str(tmp), HOME=str(tmp), XDG_CACHE_HOME=str(tmp / 'cache'),
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1', GIT_NO_LAZY_FETCH='1', GIT_ALLOW_PROTOCOL='')
    return env


def hip_flags(cc, root, target='gfx906'):
    rocm = root / 'opt/rocm-7.2.4'
    prefix = ['--target=x86_64-linux-gnu', f'--sysroot={root}', '-std=c++20', '-O3', '-DNDEBUG',
              '-DMAYA_VERSION="0.1.27"', '-DMAYA_USE_HIP=1', '-DMAYA_HIP_WAVE64=1',
              '-DMAYA_HAS_WMMA=0', '-DMAYA_HIP_ARCHS="gfx906"', '-fdebug-compilation-dir=.', '-fno-ident',
              '-Wno-unused-value', '-Wno-deprecated-declarations', '-nostdinc++',
              '-I'+str(root / 'clang-hip'), '-Iinclude/maya/hip_compat', '-Iinclude',
              '-Ithird_party/ggml', '-Isrc/ds4', '-include', 'include/maya/hip_compat/cuda_runtime.h']
    for path in ('c++/12', 'x86_64-linux-gnu/c++/12', 'c++/12/backward', 'x86_64-linux-gnu', ''):
        prefix += ['-isystem', str(root / 'usr/include' / path)]
    hip = [cc, *prefix, '-x', 'hip', f'--offload-arch={target}', f'--hip-device-lib-path={root / DEVICE}',
           f'--hip-path={rocm}', '--hip-version=7.2.53211']
    return hip, prefix


def compile_all(opt, tmp):
    env = build_env(tmp)
    cc = Path(shutil.which(opt.clang) or opt.clang).resolve()
    print(sp.check_output([cc, '--version'], env=env, text=True).splitlines()[0], flush=True)
    root = headers(tmp, opt.inputs, env)
    rocm = root / 'opt/rocm-7.2.4'
    print('PASS  nine build inputs match SHA-256', flush=True)
    _, ds = public_tree(tmp, opt.maya, env, True)
    project = ds.parent.parent
    unpack(opt.llama, LLAMA, tmp / 'llama', env, 'ggml/include')
    hip, prefix = hip_flags(cc, root)
    cpu = [cc, *prefix, '-x', 'c++', '-ffp-contract=off', '-march=broadwell', '-D__HIP_PLATFORM_AMD__=1',
           '-DMAYA_NATIVE_EXPERTS=1', '-I'+str(rocm / 'include'), '-I../llama/ggml/include']
    enabled = ['-DDS4_TEST_Q6140=1', '-DDS4_TEST_PAIR136=1', '-DDS4_TEST_IQ1_SINGLE=1']

    def run(*cmd):
        sp.run(cmd, check=True, env=env, cwd=project)

    def assembly(label, flags):
        asm, obj = tmp / f'{label}.s', tmp / f'{label}.o'
        run(*hip, *flags, '--offload-device-only', '-S', 'src/ds4/ds4_iq.cu', '-o', asm)
        run(cc.with_name('llvm-mc'), '-triple=amdgcn-amd-amdhsa', '-mcpu=gfx906', '-filetype=obj',
            asm, '-o', obj)
        symbols = sp.check_output([cc.with_name('llvm-nm'), '--undefined-only', obj], env=env)
        require(not symbols.strip(), 'unresolved AMDGPU symbols')
        info = sp.check_output([cc.with_name('llvm-readobj'), '--file-header', obj], env=env)
        require(b'AMDGPU_HSA' in info and b'AMDGCN_GFX906' in info, 'wrong object target')
        rows = list(pairs(read_asm(asm)))
        print(f'PASS  {label} gfx906 ELF, no undefined symbols, {len(rows)} selected entry points', flush=True)
        return rows

    def serial_counter(label):
        source = ds / 'ds4_main.cpp'
        original = source.read_bytes()
        patch = HERE / 'maya-rounds142.patch'
        run('git', 'apply', '--no-index', '--whitespace=error', patch)
        obj = tmp / 'cli.o'
        run(*cpu, '-Werror=format', '-c', 'src/ds4/ds4_main.cpp', '-o', obj)
        require(b'maya ds4 serve: rounds142 calls=' in obj.read_bytes(), 'missing CLI counter')
        run('git', 'apply', '--no-index', '-R', patch)
        require(source.read_bytes() == original, 'CLI reversal')
        print(f'PASS  serial counter, full x86-64 CLI object on {label}', flush=True)

    serial_counter('rank131')
    if opt.codegen:
        baseline = assembly('rank131', [])
    for label in PATCHES:
        run('git', 'apply', '--no-index', '--whitespace=error', HERE / f'{label}.patch')
    shutil.copyfile(HERE / 'maya_policy_cpu.hpp', ds / 'maya_policy_cpu.hpp')
    serial_counter('combined')
    for flags in ([], enabled):
        run(*hip, *flags, '-fsyntax-only', 'src/ds4/ds4_model.cu', 'src/ds4/ds4_iq.cu', 'src/ds4/ds4_gguf.cu')
        run(*cpu, *flags, '-fsyntax-only', 'src/ds4/ds4_main.cpp', 'src/spec/suffix_drafter.cpp')
        obj = tmp / 'iq_cpu.o'
        run(*cpu, *flags, '-c', 'src/ds4/ds4_iq_cpu.cpp', '-o', obj)
        symbols = sp.check_output([cc.with_name('llvm-nm'), obj], env=env)
        for mode in (0, 1):
            require((f'iq1s_rows_avx2ILi1ELi{mode}E'.encode() in symbols) == bool(flags), 'AVX2 dispatch')
        print('PASS  host and device syntax, x86-64 CPU object, test defines', 'on' if flags else 'off', flush=True)
    if opt.codegen:
        changed = assembly('combined', enabled)
        check(changed)
        require(baseline == changed[::2], 'control resources changed in combined build')
        with OUT.open() as stream:
            require(list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in changed],
                    'resource counts differ from the reference compiler')
        print('PASS  all 34 original HIP entries match the control and all 68 records reproduce')
    (ds / 'maya_policy_cpu.hpp').unlink()
    for label in reversed(PATCHES):
        run('git', 'apply', '--no-index', '--whitespace=error', '-R', HERE / f'{label}.patch')
    print('PASS  reversed six patches')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--codegen', action='store_true', help='also assemble both complete gfx906 device objects')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--inputs', type=Path, help='local package directory, filenames in maya_hip_inputs.csv')
    source.add_argument('--fetch', action='store_true', help='download the nine pinned inputs in a temporary directory')
    opt = parser.parse_args()
    manifest()
    if not any((opt.maya, opt.llama, opt.inputs, opt.fetch, opt.codegen)):
        print('PASS  cross-build manifest')
        return
    require(opt.maya and opt.llama and (opt.inputs or opt.fetch), 'supply --maya, --llama and --inputs or --fetch')
    with tempfile.TemporaryDirectory() as folder:
        compile_all(opt, Path(folder).resolve())


if __name__ == '__main__':
    main()
