#!/usr/bin/env python3
"""Offline link check for Maya DS4 Linux x86-64 + gfx906. Never run or install the outputs."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
from maya_hip_build import DEVICE, build_env, headers, manifest
from maya_prepare import (AUTO265, BUILD_LAYOUTS, COPY_BASES, COPY_TRIALS, READER_CONTROLS, HERE, LLAMA, PIN,
                          TRIALS, UNITS, digest, export, overlay, require)

LINK_INPUTS = HERE / 'maya_linux_inputs.csv'
FILES = HERE / 'maya_linux_units.csv'
TARGET = 'gfx906:sramecc+:xnack-'
OBS_UNITS = {'ds4_main.cpp', 'ds4_model.cu', 'ds4_gguf.cu'}
PACKED_TAGS = {'scope158': 0x140006, 'row162': 0x162006, 'row165': 0x165006}
POLL = ('flags178', 'nap227', 'bank228', 'triple178', 'burst302')
FETCH = ('ack177', *POLL, 'split193', 'ticks226')
HOST_ONLY = {'ring213': b'ds4: ring213 device=%d slots=%d',
             'lifetime214': b'ds4: lifetime214: CUDA%d stream state unknown'}
KERNELS = ('route190', 'finite191', 'dpp195', 'attn199', 'shape200', 'hot202', 'dual203')
QUANT = ('live152', 'wave222')
BUFFERS = {
    'light223': ({'ds4_iq.cu'}, b'light223 allocation failed'),
    'scratch224': ({'ds4_gguf.cu'}, b'scratch224: cudaMalloc failed'),
    'limit225': ({'ds4_iq.cu', 'ds4_gguf.cu'}, b'light_limit225'),
}
PAIRED = ('pair248','stage251','share253','index259')
FOLD = ('gate258', 'down258', 'fold258')
IQ_CONTROLS = {'addr276': 'step273', 'perm276': 'perm273', 'perm292-fill': 'perm276', 'perm292': 'perm276',
               'down293-8k': 'stop272', 'down293': 'stop272', 'code294': 'down293-8k', 'gate295': 'perm292-fill',
               'grid296': 'code294', 'cap297': 'gate295'}
GROUP = ('group261', 'parallel261')
SIGNS = ('signs263', 'iq2v263', *AUTO265)
ISOLATED = ('bonus166', 'point167', 'pack206', 'mask208', 'queue169', 'inline174', 'pair179', 'sum204', *PAIRED,
            'next184', 'rewrite186', 'resident209', 'cost230', 'perm255', 'sign269', 'pick271', 'stop272',
            'step273', 'perm273', *IQ_CONTROLS, *FOLD, *COPY_TRIALS, *QUANT, *KERNELS,
            *FETCH, *HOST_ONLY, *BUFFERS, *GROUP, *SIGNS, 'bands313')
START = ['Scrt1.o', 'crti.o', 'crtbeginS.o']
END = ['libhipblas.so.3.2.70204', 'libamdhip64.so.7.2.70204', 'libstdc++.so.6.0.30',
       'libm.so.6', 'libgcc.a', 'libgcc_s.so.1', 'libc.so.6', 'libc_nonshared.a',
       'ld-linux-x86-64.so.2', 'crtendS.o', 'crtn.o']
LIBS = {'libhipblas.so.3', 'libamdhip64.so.7', 'libstdc++.so.6', 'libm.so.6', 'libgcc_s.so.1',
        'libc.so.6', 'ld-linux-x86-64.so.2'}
SCOPES = {'maya-ds4': 16, 'maya_spec': 3, 'maya_kernels_cpu': 17, 'maya_core': 6,
          'maya_glm_v100': 1, 'maya_mmq': 23, 'maya_kernels': 6, 'ggml-base': 9, 'ggml-cpu': 15}


def inputs():
    with LINK_INPUTS.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({r['file'] for r in rows}) == 6, 'link manifest length')
    for r in rows:
        parsed = urllib.parse.urlsplit(r['url'])
        require(parsed.scheme == 'https' and parsed.netloc in {'repo.radeon.com', 'deb.debian.org'} and
                parsed.path.endswith('_amd64.deb') and not parsed.query and not parsed.fragment, 'package URL')
        require(re.fullmatch(r'[a-z0-9+_-]+\.deb', r['file']) and 0 < int(r['bytes']) < 15000000 and
                re.fullmatch(r'[0-9a-f]{64}', r['sha256']), 'package identity')
    return rows


def units():
    with FILES.open() as f:
        rows = list(csv.DictReader(f))
    require(Counter(r['target'] for r in rows) == SCOPES and len({r['source'] for r in rows}) == 96, 'unit count')
    require({Path(r['source']).name for r in rows if r['target'] == 'maya-ds4'} == UNITS, 'wrong DS4 target')
    for r in rows:
        path = Path(r['source'])
        require(path.parts[0] in ('maya', 'llama.cpp') and '..' not in path.parts and
                path.suffix in ('.c', '.cpp', '.cu'), 'source name')
        for flag in r['options'].split():
            require(re.fullmatch(r'-m(?:avx|bmi|fma|f16c|sse|ssse)[\w.]*', flag) or flag in
                    ('-ffp-contract=off', '-ffp-contract=on', '-DMAYA_GLM_LANE_ROW4_KERNELS=1'), 'unit option')
    return rows


def libraries(root, folder, env):
    # Extract the selected regular files only. No package scripts, drivers or system changes.
    lib = root / 'libs'
    lib.mkdir()
    wanted = set(START + END)
    for r in [*inputs(), next(x for x in manifest() if x['file'] == 'libc.deb')]:
        size = int(r['bytes'])
        package = root / r['file']
        if not package.exists():
            if folder:
                with (folder / r['file']).open('rb') as f:
                    data = f.read(size+1)
            else:
                with urllib.request.urlopen(r['url'], timeout=90) as f:
                    data = f.read(size+1)
            with package.open('xb') as f:
                f.write(data)
        require(package.stat().st_size == size and digest(package) == r['sha256'], 'link input digest')
        names = sp.check_output(['ar', 't', package], env=env, text=True).splitlines()
        data_name, = [name for name in names if name in ('data.tar.gz', 'data.tar.xz')]
        payload = sp.check_output(['ar', 'p', package, data_name], env=env)
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in wanted:
                    with (lib / name).open('xb') as dst:
                        dst.write(archive.extractfile(member).read())
                    wanted.remove(name)
    require(not wanted, 'missing startup objects or libraries')


def compile_one(root, env, cc, r, index, mode, *, assembly=False):
    src, target = r['source'], r['target']
    path = Path(src)
    hip = path.suffix == '.cu'
    c = path.suffix == '.c'
    sysroot = root / 'headers'
    rocm = sysroot / 'opt/rocm-7.2.4'
    obj = root / ('unit-%02d-%s.%s' % (index,mode,'s' if assembly else 'o'))
    require((root / src).is_file() and not obj.exists(), 'missing source or reused object')
    args = [cc.with_name('clang') if c else cc, '--target=x86_64-linux-gnu', f'--sysroot={sysroot}',
            '-O3', '-DNDEBUG', '-fPIC', '-ffile-prefix-map=' + str(root) + '=.', '-fdebug-compilation-dir=.',
            '-fno-ident', '-Wno-unused-value', '-Wno-deprecated-declarations']
    if not c:
        args += ['-std=c++17' if target.startswith('ggml-') else '-std=c++20', '-nostdinc++']
        for sub in ('c++/12', 'x86_64-linux-gnu/c++/12', 'c++/12/backward'):
            args += ['-isystem', str(sysroot / 'usr/include' / sub)]
    else:
        args += ['-std=gnu11']
    for sub in ('x86_64-linux-gnu', ''):
        args += ['-isystem', str(sysroot / 'usr/include' / sub)]
    if hip:
        args += ['-x', 'hip', '--offload-arch=' + TARGET, '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                 '-cuid=maya_linux_' + str(index), '-fno-fast-math', '--hip-device-lib-path=' + str(sysroot / DEVICE),
                 '--hip-path=' + str(rocm), '--hip-version=7.2.53211', '-Iheaders/clang-hip']
    if target.startswith('maya'):
        args += ['-DDS4_CUDA_PEER_AR=1', '-DMAYA_VERSION="0.1.27"', '-Imaya/include']
    if target in ('maya-ds4', 'maya_core', 'maya_kernels'):
        args += ['-DMAYA_USE_HIP=1', '-DMAYA_HIP_WAVE64=1', '-DMAYA_HAS_WMMA=0', '-DMAYA_HIP_ARCHS="gfx906"',
                 '-D__HIP_PLATFORM_AMD__=1', '-Imaya/include/maya/hip_compat', '-Imaya/third_party/ggml',
                 '-include', 'maya/include/maya/hip_compat/cuda_runtime.h', '-isystem', str(rocm / 'include')]
    if target in ('maya-ds4', 'maya_kernels_cpu'):
        args += ['-DMAYA_NATIVE_EXPERTS=1', '-Illama.cpp/ggml/include', '-Imaya/third_party/ggml']
    if target == 'maya-ds4':
        args += ['-Imaya/src/ds4', '-Igenerated', '-march=broadwell'] if not hip else ['-Imaya/src/ds4']
    if target == 'maya_mmq':
        args += ['-DGGML_USE_HIP=1', '-D__HIP_PLATFORM_AMD__=1', '-Illama.cpp/ggml/include', '-Illama.cpp/ggml/src',
                 '-Illama.cpp/ggml/src/ggml-cuda', '-isystem', str(rocm / 'include')]
    if target.startswith('ggml-'):
        args += ['-DGGML_SCHED_MAX_COPIES=4', '-D_GNU_SOURCE', '-D_XOPEN_SOURCE=600',
                 '-Illama.cpp/ggml/src', '-Illama.cpp/ggml/include', '-Igenerated']
    if target == 'ggml-cpu':
        args += ['-DGGML_AVX', '-DGGML_AVX2', '-DGGML_BMI2', '-DGGML_F16C', '-DGGML_FMA',
                 '-DGGML_USE_CPU_REPACK', '-Illama.cpp/ggml', '-Illama.cpp/ggml/src/ggml-cpu']
    if mode == 'wave':
        require(path.name == 'ds4_iq.cu', 'unexpected wave unit')
        args.append('-DDS4_TEST_LANE145=1')
    elif mode == 'observer':
        require(path.name in OBS_UNITS, 'unexpected observer unit')
        args += ['-DDS4_TEST_SAMPLE150=1', '-Werror=format']
    elif mode in PACKED_TAGS or mode in ISOLATED:
        args += TRIALS['scope158-wo_b' if mode == 'scope158' else mode].flags('trial', 'HIP' if hip else 'CXX')
    else:
        require(mode == 'block' or (mode == 'signs-off' and path.name == 'ds4_iq_cpu.cpp') or
                (mode == 'iq-off' and path.name == 'ds4_iq.cu') or
                (mode == 'model-off' and path.name == 'ds4_model.cu'), 'unknown build')
    print(f'{index+1:02d} {mode} {src}', file=sys.stderr, flush=True)
    sp.run([*args, *r['options'].split(), '-S' if assembly else '-c', src, '-o', obj], env=env, cwd=root, check=True)
    return obj


def seed(root, opt):
    env = build_env(root)
    # DS4 embeds __DATE__ and __TIME__ in a lane calibration key. Freeze only
    # this disposable link check at the pinned Maya commit time.
    env.update(SOURCE_DATE_EPOCH='1797813608', TZ='UTC', LC_ALL='C')
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    env['PATH'] = str(cc.parent) + os.pathsep + env['PATH']
    require(shutil.which('ld.lld', path=env['PATH']), 'ld.lld missing')
    print(sp.check_output([cc, '--version'], env=env, text=True).splitlines()[0], file=sys.stderr, flush=True)
    headers(root, opt.inputs, env)
    libraries(root, opt.link_inputs or opt.inputs, env)
    export(root, opt.maya, opt.llama)
    stamp = sp.check_output(['git', '-C', opt.maya, 'show', '-s', '--format=%ct', PIN],
                            env=env, text=True).strip()
    require(stamp == env['SOURCE_DATE_EPOCH'], 'Maya time mismatch')
    if not opt.isolated:
        overlay(root, TRIALS['scope158-wo_b' if opt.scoped == 'scope158' else opt.scoped or 'lane145'])
    require((root / 'maya/VERSION').read_text().strip() == '1.2.35' and
            'project(maya VERSION 0.1.27 LANGUAGES CXX)' in (root / 'maya/CMakeLists.txt').read_text(), 'Maya version')
    generated = root / 'generated'
    generated.mkdir()
    (generated / 'ggml-version.h').write_text('#pragma once\n#define GGML_VERSION "0.24.0"\n'
                                               f'#define GGML_COMMIT "{LLAMA[:12]}"\n')
    (generated / 'maya_build_id.h').write_text(f'#define MAYA_BUILD_ID "{PIN[:12]}-pilot-link-check"\n'
                                                '#define MAYA_RELEASE "1.2.35"\n')
    return cc, env


def link(root, env, objects, name):
    out = root / ('maya-ds4-' + name)
    require(len(objects) == 96 and not out.exists(), 'unexpected object or output count')
    lib = root / 'libs'
    sp.run(['ld.lld', '-m', 'elf_x86_64', '-pie', '--no-undefined', '--threads=1', '--as-needed', '--gc-sections',
            '-z', 'relro', '-z', 'now', '-z', 'noexecstack', '--dynamic-linker=/lib64/ld-linux-x86-64.so.2',
            '--build-id', '-o', out, *(lib / x for x in START), *objects, *(lib / x for x in END)],
           cwd=root, env=env, check=True)
    return out


def bundles(blob):
    """Read the actual linked section. Accept exactly one gfx906 image per host bundle."""
    magic = b'__CLANG_OFFLOAD_BUNDLE__'
    pos = 0
    while pos < len(blob):
        require(blob.startswith(magic, pos) and len(blob) - pos >= 4096, 'offload signature or short header')
        head = pos + len(magic)
        require(struct.unpack_from('<Q', blob, head)[0] == 2, 'bundle entry count')
        head += 8
        entries = {}
        for _ in range(2):
            start, size, n = struct.unpack_from('<QQQ', blob, head)
            head += 24
            require(0 < n <= 128 and pos+start+size <= len(blob), 'bundle entry outside image')
            entries[blob[head:head+n].decode('ascii')] = start, size
            head += n
        host, gpu = 'host-x86_64-unknown-linux-gnu-', 'hipv4-amdgcn-amd-amdhsa--' + TARGET
        require(set(entries) == {host, gpu} and entries[host] == (4096, 0), 'unexpected target')
        start, size = entries[gpu]
        require(start == 4096 and not any(blob[head:pos+start]) and size > 64, 'bad device extent')
        data = blob[pos+start:pos+start+size]
        require(data.startswith(b'\x7fELF\x02\x01') and struct.unpack_from('<HH', data, 16) == (3, 224),
                'expected ELF64 AMDGPU shared object')
        yield data
        end = pos+start+size
        pos = (end+4095) & ~4095
        require(not any(blob[end:pos]), 'nonzero bundle padding')


def outside_iq(data, note, iq):
    """Cover host code, data, headers, other images and padding. Mask only the GNU ID and IQ body."""
    at, size = note
    require(size == 36 and data[at:at+16] == struct.pack('<III4s', 4, 20, 3, b'GNU\0'), 'GNU build ID')
    offset = data.find(iq)
    require(offset >= at+size and data.find(iq, offset+1) < 0, 'missing or duplicated IQ image')
    h = hashlib.sha256()
    h.update(struct.pack('<QQQ', at, offset, len(iq)))
    h.update(data[:at+16])
    h.update(data[at+size:offset])
    h.update(data[offset+len(iq):])
    return h.hexdigest()


def packed_entries(syms, tool, obj, tag):
    """Verify all 34 pairs of dense prompt/decode entry points in the final IQ image."""
    from maya_q6_isa import OUT, check, shape
    from maya_ne143 import host_check
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    check(rows)
    expected = Counter((r['kernel'], int(r['columns']), r['variant']) for r in rows)
    require(Counter(filter(None, map(shape, syms))) == expected, 'missing Q6_K entry or control')
    extra = sum(f'Li{tag}E' in sym for sym in syms)
    require(extra == 65, 'unexpected number of packed descriptors')
    # Prompt handles have external linkage. The decode handles have local linkage.
    decode = {sym for sym in syms if (key := shape(sym)) and key[0] != 'prompt'}
    require(len(decode) == 66, 'incomplete Q6_K decode set')
    host_check(tool, obj, decode, True, ())
    return extra


def inspect(root, env, cc, path, scoped=None, point=False):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    data = path.read_bytes()
    info = tool('llvm-readelf', '-h', '-lW', '-d', '-S', path)
    for marker in ('X86-64', '/lib64/ld-linux-x86-64.so.2', 'NOW PIE', '.hip_fatbin', 'GNU_RELRO'):
        require(marker in info, 'missing ELF marker ' + marker)
    require(re.search(r'GNU_STACK\s+(?:0x\w+\s+){5}RW\s+', info), 'unexpected stack flags')
    require(set(re.findall(r'\(NEEDED\).*?\[([^]]+)\]', info)) == LIBS, 'unexpected dynamic libraries')
    require('RUNPATH' not in info and 'RPATH' not in info, 'embedded runtime search path')
    require(re.search(r'^.* T main$', tool('llvm-nm', path), re.M), 'missing CLI entry')
    require(os.fsencode(root) not in data and os.fsencode(HERE) not in data, 'build path in CLI')
    for marker in (b'fixed planner 105', b'cache123 enabled', b'rank131 table', b'rounds142 calls',
                   (PIN[:12] + '-pilot-link-check').encode()):
        require(marker in data, 'missing feature marker')
    if scoped:
        require(scoped in PACKED_TAGS, 'unknown packed build')
        for marker in (b'DS4_TEST_Q6140\0', b'DS4_TEST_Q6140_SCOPE\0', scoped.encode()+b' %d %d %d %zu'):
            require(marker in data, 'missing scoped upload path')
        require((b'wo_b_row162\0' in data) == (scoped == 'row162'), 'wrong row layout selector')
        require((b'wq_b_row165\0' in data) == (scoped == 'row165'), 'wrong query layout selector')
    off, length = (int(x, 16) for x in re.search(
        r'\] \.hip_fatbin\s+PROGBITS\s+\w+ (\w+) (\w+)', info).groups())
    note = tuple(int(x, 16) for x in re.search(
        r'\] \.note\.gnu\.build-id\s+NOTE\s+\w+ (\w+) (\w+)', info).groups())
    digests, kernels, iq = [], 0, None
    extra = 0
    with tempfile.TemporaryDirectory(dir=root) as folder:
        co = Path(folder) / 'device.co'
        for part in bundles(data[off:off+length]):
            co.write_bytes(part)
            require(not tool('llvm-nm', '-u', co).strip(), 'unresolved device symbol')
            head = tool('llvm-readobj', '--file-header', co)
            require(all(k in head for k in ('AMDGPU_HSA', 'AMDGCN_GFX906', 'SRAMECC_ON', 'XNACK_OFF')),
                    'inconsistent device header')
            syms = re.findall(r'^[a-f0-9]+ R (\S+)\.kd$', tool('llvm-nm', co), re.M)
            kernels += len(syms)
            if any('hp_add_f16_kernel' in s for s in syms) and path.name in {
                    'maya-ds4-' + label for label in ('block', *GROUP)}:
                wave = path.name != 'maya-ds4-block'
                require(len(syms) == 5 + wave and sum('group261_kernel' in s for s in syms) == wave,
                        'unexpected model kernels')
                (root / (path.name + '.model.co')).write_bytes(part)
            if any('moe_win_group_par_kernel' in s for s in syms) and path.name == 'maya-ds4-block':
                (root / (path.name + '.glm.co')).write_bytes(part)
            if any('route_publish_kernel' in s for s in syms) and path.name in {
                    'maya-ds4-' + label for label in ('block', *KERNELS)}:
                (root / (path.name + '.route.co')).write_bytes(part)
            if any('stream_fetch_kernel' in s for s in syms) and path.name in {
                    'maya-ds4-' + label for label in ('block', *FETCH)}:
                (root / (path.name + '.fetch.co')).write_bytes(part)
            if any('mx_combine_kernel' in s for s in syms) and path.name in {
                    'maya-ds4-' + label for label in ('block', 'resident209', *QUANT)}:
                (root / (path.name + '.gguf.co')).write_bytes(part)
            if any('sampler_greedy_kernel' in sym for sym in syms):
                require(len(syms) == 4 + point and sum('point167_kernel' in s for s in syms) == point,
                        'unexpected sampler kernels')
                if point or path.name == 'maya-ds4-block':
                    (root / (path.name + '.sampler.co')).write_bytes(part)
            if any('14gate_up_kernelILi19ELi4' in sym for sym in syms):
                if scoped:
                    idx, = [j for j, r in enumerate(units()) if r['source'].endswith('/ds4_iq.cu')]
                    tag = PACKED_TAGS[scoped]
                    extra = packed_entries(syms, tool, root / f'unit-{idx:02d}-{scoped}.o', tag)
                require(iq is None and len(syms) == 1445 + extra, 'unexpected IQ image')
                iq = len(digests)
                other = outside_iq(data, note, part)
                if not scoped:
                    (root / (path.name + '.co')).write_bytes(part)
            digests.append(hashlib.sha256(part).hexdigest())
    shape = path.name in {'maya-ds4-' + label for label in ('shape200', 'hot202', 'dual203', 'resident209', *QUANT)}
    group = path.name in {'maya-ds4-' + label for label in GROUP}
    require(len(digests) == 33 and iq is not None and kernels == 4172 + extra + point + shape + group,
            'incomplete HIP payload')
    print(f'PASS  {path.name} {len(data):,} bytes, {len(digests)} HIP images, {kernels:,} descriptors',
          file=sys.stderr, flush=True)
    return dict(binary_sha256=digest(path), binary_bytes=len(data), hip_bytes=length,
                device_images=len(digests), descriptors=kernels, iq_index=iq, outside_iq_sha256=other), digests


def compare(root, cc, env, observer=False):
    from maya_lane145 import compare_images

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    a, b = ('maya-ds4-' + arm for arm in ('block', 'wave'))
    (left, ad), (right, bd) = [inspect(root, env, cc, root / name) for name in (a, b)]
    changed = [i for i, (x, y) in enumerate(zip(ad, bd)) if x != y]
    require(changed == [left['iq_index']] == [right['iq_index']], 'unexpected device differences')
    require(left['outside_iq_sha256'] == right['outside_iq_sha256'], 'changes outside IQ and GNU build ID')
    compare_images(tool, root, a, b, False)
    if observer:
        path = root / 'maya-ds4-observer'
        check, images = inspect(root, env, cc, path)
        require(b'sample150_end %llu' in path.read_bytes() and
                b'sample150_end %llu' not in (root / a).read_bytes(), 'wrong observer state')
        require(images == ad, 'observer changed device code')
        print('PASS  observer compiled into host binary, 33 device images byte-identical', file=sys.stderr)
        return left, right, check
    return left, right


def series_for(mode):
    if mode == 'burst302':
        return ('flags178', 'triple178', 'burst302')
    if mode in POLL:
        return ('flags178',) if mode == 'flags178' else ('flags178', mode)
    return QUANT[:QUANT.index(mode) + 1]


def build(root, opt):
    cc, env = seed(root, opt)
    rows = units()
    if opt.scoped:
        mode = opt.scoped
        objects = [compile_one(root, env, cc, r, i, mode) for i, r in enumerate(rows)]
        cli = link(root, env, objects, mode)
        summary, _ = inspect(root, env, cc, cli, scoped=mode)
        return [summary]
    objects = [compile_one(root, env, cc, r, i, 'block') for i, r in enumerate(rows)]
    link(root, env, objects, 'block')
    if opt.isolated:
        mode = opt.isolated
        point = mode == 'point167'
        original = root / 'maya-ds4-block'
        if mode in BUFFERS or mode == 'buffers':
            base, left = inspect(root, env, cc, original)
            results = [base]
            for label in BUFFERS if mode == 'buffers' else (mode,):
                selected, marker = BUFFERS[label]
                targets = {Path(r['source']).name: i for i, r in enumerate(rows)
                           if Path(r['source']).name in selected}
                require(targets.keys() == selected, 'buffer unit coverage')
                overlay(root, TRIALS[label])
                trial_objects = objects.copy()
                for i in targets.values():
                    trial_objects[i] = compile_one(root, env, cc, rows[i], i, label)
                candidate = link(root, env, trial_objects, label)
                trial, right = inspect(root, env, cc, candidate)
                require(left == right, label + ' changed device images')
                data = candidate.read_bytes()
                require(not TRIALS[label].runtime and marker not in original.read_bytes() and
                        [key for key, (_, token) in BUFFERS.items() if token in data] == [label],
                        'wrong isolated host build')
                results.append(trial)
                overlay(root, TRIALS[label], reverse=True)
                print('PASS ', label, 'isolated build, all device images identical', file=sys.stderr)
            return results
        if mode in ('perm255', 'sign269', 'pick271', 'stop272', 'step273', 'perm273', *IQ_CONTROLS, *FOLD):
            if mode == 'perm255':
                from maya_perm255 import verify_images
            elif mode == 'sign269':
                from maya_sign269 import verify_images
            elif mode in ('pick271', 'stop272'):
                from maya_pick271 import verify_images
            elif mode in ('step273', 'perm273'):
                from maya_step273 import verify_images
            elif mode in ('addr276', 'perm276'):
                from maya_addr276 import verify_images
            elif mode in ('perm292-fill', 'perm292', 'gate295'):
                from maya_perm292 import verify_images
            elif mode in ('down293-8k', 'down293', 'code294'):
                from maya_down293 import verify_images
            elif mode in ('grid296', 'cap297'):
                from maya_grid296 import verify_images
            else:
                from maya_fold258 import verify_images
            base, left = inspect(root, env, cc, original)
            i, = [j for j, r in enumerate(rows) if r['source'].endswith('/ds4_iq.cu')]
            overlay(root, TRIALS[mode])
            if mode == 'perm273':
                # The control uses exactly the published permutation trial.
                import maya_perm255
                objects[i] = compile_one(root, env, cc, rows[i], i, 'perm255')
                control = link(root, env, objects, 'perm255')
                base, prior = inspect(root, env, cc, control)
                maya_perm255.verify_images(root, cc, env, original, control, left, prior, objects[i])
                original, left = control, prior
            elif mode in IQ_CONTROLS:
                label = IQ_CONTROLS[mode]
                objects[i] = compile_one(root, env, cc, rows[i], i, label)
                original = link(root, env, objects, label)
                base, left = inspect(root, env, cc, original)
            else:
                off = compile_one(root, env, cc, rows[i], i, 'iq-off')
                require(off.read_bytes() == objects[i].read_bytes(), mode + ' changed control')
            objects[i] = compile_one(root, env, cc, rows[i], i, mode)
            candidate = link(root, env, objects, mode)
            trial, right = inspect(root, env, cc, candidate)
            options = {'arm': mode} if mode in ('pick271', 'stop272', 'step273', 'perm273', *IQ_CONTROLS) else {}
            verify_images(root, cc, env, original, candidate, left, right, objects[i], **options)
            overlay(root, TRIALS[mode], reverse=True)
            return [base, trial]
        if mode in QUANT or mode in POLL:
            if mode in POLL:
                from maya_ack177 import verify_images
                unit = '/ds4_model.cu'
            else:
                from maya_resident209 import verify_images
                unit = '/ds4_gguf.cu'
            base, left = inspect(root, env, cc, original)
            results = [base]
            i, = [j for j, r in enumerate(rows) if r['source'].endswith(unit)]
            for label in series_for(mode):
                require(not TRIALS[label].runtime, 'expected a compile-time flag')
                overlay(root, TRIALS[label])
                objects[i] = compile_one(root, env, cc, rows[i], i, label)
                candidate = link(root, env, objects, label)
                trial, right = inspect(root, env, cc, candidate)
                if mode in POLL:
                    verify_images(root, cc, env, original, candidate, left, right)
                    original, left = candidate, right
                else:
                    verify_images(root, cc, env, original, candidate, left, right, mode=label)
                results.append(trial)
                overlay(root, TRIALS[label], reverse=True)
            return results
        overlay(root, TRIALS[mode])
        selected = {'ds4_model.cu', 'sampler.cu'} if point else {'ds4_model.cu'}
        if mode == 'rewrite186':
            selected = {'ds4_main.cpp', 'suffix_drafter.cpp'}
        elif mode == 'ticks226':
            selected = OBS_UNITS
        elif mode in COPY_TRIALS or mode in PAIRED:
            selected = {'ds4_model.cu','ds4_iq_cpu.cpp'}
        elif mode in SIGNS:
            selected = {'ds4_iq_cpu.cpp'}
        elif mode in KERNELS:
            selected = {'ds4_kernels.cu'}
        elif mode in ('split193', 'resident209'):
            selected = {'ds4_model.cu', 'ds4_gguf.cu'}
        targets = {Path(r['source']).name: i for i, r in enumerate(rows) if Path(r['source']).name in selected}
        require(targets.keys() == selected, 'isolated unit coverage')
        if mode in SIGNS:
            i = targets['ds4_iq_cpu.cpp']
            off = compile_one(root, env, cc, rows[i], i, 'signs-off')
            require(off.read_bytes() == objects[i].read_bytes(), 'disabled IQ2 trial changed CPU object')
        if mode in GROUP:
            i = targets['ds4_model.cu']
            off = compile_one(root, env, cc, rows[i], i, 'model-off')
            require(off.read_bytes() == objects[i].read_bytes(), 'disabled grouping changed the model object')
        for i in targets.values():
            objects[i] = compile_one(root, env, cc, rows[i], i, mode)
        candidate = link(root, env, objects, mode)
        base, left = inspect(root, env, cc, original)
        trial, right = inspect(root, env, cc, candidate, point=point)
        if mode in GROUP:
            from maya_group261 import verify_images
            verify_images(root, cc, env, original, candidate, left, right, objects[targets['ds4_model.cu']])
            overlay(root, TRIALS[mode], reverse=True)
            return [base, trial]
        if point:
            from maya_point167 import verify_images
            verify_images(root, cc, env, original, candidate, left, right, objects[targets['sampler.cu']])
        elif mode in KERNELS:
            from maya_route190 import verify_images
            verify_images(root, cc, env, original, candidate, left, right, mode=mode)
            return [base, trial]
        elif mode == 'resident209':
            from maya_resident209 import verify_images
            verify_images(root, cc, env, original, candidate, left, right)
        elif mode in FETCH:
            from maya_ack177 import verify_images
            verify_images(root, cc, env, original, candidate, left, right)
            if mode == 'ticks226':
                markers = (b'sample150_end %llu', b'ticks226 %llu %d %d %u %u', b'DS4_TEST_SAMPLE150')
                for path, enabled in ((original, False), (candidate, True)):
                    data = path.read_bytes()
                    require(all((m in data) == enabled for m in markers), 'wrong clock observer')
                return [base, trial]
        else:
            require(left == right, 'host trial changed device images')
            print('PASS  all device images identical across builds', file=sys.stderr)
            if mode in SIGNS:
                fixed = (b'DS4_TEST_SIGNS263\0', b'DS4_TEST_IQ2V263\0', b'ds4: signs263 mode=%d\n\0')
                automatic = (b'DS4_TEST_AUDIT265\0', b'ds4: auto265 width=%d gate=%d down=%d,%d,%d mode=%d\n\0',
                             *((TRIALS[k].switch+'\0').encode() for k in AUTO265))
                for path, enabled in ((original, False), (candidate, True)):
                    image = path.read_bytes()
                    for marker in (*fixed,*automatic):
                        active = enabled and ((marker in automatic)==(mode in AUTO265))
                        require((marker in image) == active, 'wrong IQ2 switch or dispatch marker')
                overlay(root, TRIALS[mode], reverse=True)
                return [base, trial]
            if mode in PAIRED:
                for path, enabled in ((original,False),(candidate,True)):
                    image = path.read_bytes()
                    for kind in PAIRED:
                        for marker in (TRIALS[kind].switch+'\0',f'ds4: {kind} ready',f'ds4: {kind} selected n=%d fma=%d'):
                            active = kind==mode or (kind=='stage251' and mode=='share253')
                            require((marker.encode() in image)==(enabled and active),'wrong paired scales build')
                    require(b'DS4_TEST_PLANES233_FILE\0' not in image,'unexpected CPU copies')
                return [base,trial]
            if mode in COPY_TRIALS:
                markers = (b'DS4_TEST_PLANES233\0',b'DS4_TEST_PLANES233_FILE\0')
                for path, enabled in ((original,False),(candidate,True)):
                    image = path.read_bytes()
                    require(all((m in image)==enabled for m in markers),'wrong static IQ1_S copy build')
                    for m in (b'DS4_TEST_BUILD242\0',b'ds4: build242 table=%d us=%lld'):
                        require((m in image)==(mode in BUILD_LAYOUTS and enabled),'wrong encoder trial')
                    for kind in COPY_TRIALS.keys()-COPY_BASES.keys():
                        names = (f'XS{kind[-3:]}v1\n', f'ds4: {kind} ready full=', f'ds4: {kind} selected %s')
                        require(all((m.encode() in image)==(kind==COPY_BASES.get(mode,mode) and enabled) for m in names),
                                'mixed IQ1_S layouts')
                if mode in READER_CONTROLS or mode=='cap304':
                    if mode=='cap304':
                        prior, i = 'duo290', targets['ds4_model.cu']
                        require(TRIALS[mode].flags('trial','CXX')==TRIALS[prior].flags('trial','CXX'),
                                'copy reader configuration changed')
                        markers = (b'DS4_TEST_CAP304\0',b'DS4_TEST_CAP304_MBPS\0',b'DS4_TEST_CAP304_RATE\0',
                                   b'ds4: cap304 selected original rows')
                        image = candidate.read_bytes()
                        require(all(m in image for m in markers),'missing cap304 gate')
                    else:
                        prior, i = READER_CONTROLS[mode], targets['ds4_iq_cpu.cpp']
                    objects[i] = compile_one(root, env, cc, rows[i], i, prior)
                    control = link(root, env, objects, prior)
                    reference, images = inspect(root, env, cc, control)
                    with (HERE.parent / 'docs/data' / f'maya-{prior}-linux.csv').open() as stream:
                        _, known = csv.DictReader(stream)
                    require(known == dict(arm=prior, **{k:str(v) for k,v in reference.items()}) and
                            images == left and reference != trial, 'disabled reader differs or trial vanished')
                    overlay(root, TRIALS[mode], reverse=True)
                    return [reference, trial]
                return [base,trial]
            if mode == 'cost230':
                markers = (b'DS4_TEST_COST230\0', b'cost230_begin 1', b'cost230_row %d %d %d %d %d',
                           b'cost230_end %llu %llu %llu %d %llu %llu')
                for path, enabled in ((original, False), (candidate, True)):
                    image = path.read_bytes()
                    require(all((m in image) == enabled for m in markers), 'wrong host timing observer')
                return [base, trial]
            if mode in HOST_ONLY:
                marker = HOST_ONLY[mode]
                require(not TRIALS[mode].runtime and marker not in original.read_bytes() and
                        marker in candidate.read_bytes(), 'wrong isolated host build')
                return [base, trial]
        switch = TRIALS[mode].switch
        message = {
            'ack177': 'ds4: ack177 on=%d launches=%llu selected=%llu',
            'split193': 'ds4: split193 end on=%d visits=%llu eligible=%llu split=%llu copied=%llu matrices=%llu',
            'resident209': 'ds4: resident209 end on=%d visits=%llu eligible=%llu dual=%llu resident=%llu pulled=%llu paired=%llu',
            'queue169': 'ds4: queue169 on=%d batches=%llu entries=%llu changed=%llu moved=%llu first=%llu',
            'pair179': 'ds4: pair179 on=%d batches=%llu entries=%llu saved=%llu',
            'bands313': 'ds4: bands313 on=%d calls=%llu jobs=%d',
            'sum204': 'ds4: sum204 on=%d batches=%llu entries=%llu groups=%llu',
            'pack206': 'ds4: pack206 on=%d stages=%llu words=%llu calls=%llu bytes=%llu',
            'mask208': 'ds4: mask208 on=%d checks=%llu protected=%llu',
            'next184': 'ds4: next184 on=%d samples=%llu dropped=%llu',
            'rewrite186': 'ds4: rewrite186 on=%d aligned=%u learned=%u changed=%u used=%u hit=%u miss=%u',
            'inline174': 'ds4: inline174 on=%d batches=%llu eligible=%llu experts=%llu late=%llu',
        }.get(mode, 'ds4: '+mode+' on=%d full=%d')
        for path, enabled in ((original, False), (candidate, True)):
            data = path.read_bytes()
            for marker in (switch+'\0', switch+'_AUDIT\0', message):
                require((marker.encode() in data) == enabled, 'missing or unexpected trial path')
        print(f'PASS  {mode} switches and audit coverage', file=sys.stderr)
        return [base, trial]
    # Only the IQ implementation reads the wave switch. Reuse 95 objects to isolate it.
    i, = [j for j, r in enumerate(rows) if r['source'].endswith('/ds4_iq.cu')]
    wave = objects.copy()
    wave[i] = compile_one(root, env, cc, rows[i], i, 'wave')
    link(root, env, wave, 'wave')
    if opt.observer:
        overlay(root, TRIALS['lane145'], True)
        overlay(root, TRIALS['sample150'])
        for i, row in enumerate(rows):
            if Path(row['source']).name in OBS_UNITS:
                objects[i] = compile_one(root, env, cc, row, i, 'observer')
        link(root, env, objects, 'observer')
    return compare(root, cc, env, opt.observer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--clang', default='clang++')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--observer', action='store_true', help='also link sample150 and compare all device images')
    for label, role in zip(PACKED_TAGS, ('single-projection', 'aligned output', 'aligned query'), strict=True):
        mode.add_argument('--'+label, action='store_const', dest='scoped', const=label,
                          help='only build the ' + role + ' Q6_K executable')
    mode.add_argument('--buffers', action='store_const', dest='isolated', const='buffers',
                      help='link the three isolated buffer and row limit trials against one control')
    for label in ISOLATED:
        mode.add_argument('--'+label, action='store_const', dest='isolated', const=label,
                          help='link baseline and ' + label + ' overlay')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--fetch', action='store_true')
    parser.add_argument('--link-inputs', type=Path, help='optional separate directory with six link packages')
    opt = parser.parse_args()
    inputs()
    units()
    if not any((opt.maya, opt.llama, opt.inputs, opt.fetch, opt.link_inputs, opt.observer, opt.scoped, opt.isolated)):
        print('PASS  Maya Linux link manifests, 96 units and six additional inputs')
        return
    if not (opt.maya and opt.llama and (opt.inputs or opt.fetch)) or (opt.link_inputs and not opt.inputs):
        parser.error('specify --maya, --llama, and --inputs or --fetch')
    with tempfile.TemporaryDirectory(prefix='maya-linux-') as tmp:
        result = build(Path(tmp).resolve(), opt)
    writer = csv.DictWriter(sys.stdout, fieldnames=['arm', *result[0]], lineterminator='\n')
    writer.writeheader()
    arms = ('block', 'wave', 'observer') if opt.observer else ('block', 'wave')
    if opt.scoped:
        arms = (opt.scoped,)
    elif opt.isolated == 'buffers':
        arms = ('block', *BUFFERS)
    elif opt.isolated == 'perm273':
        arms = ('perm255', 'perm273')
    elif opt.isolated in IQ_CONTROLS:
        arms = (IQ_CONTROLS[opt.isolated], opt.isolated)
    elif opt.isolated=='cap304':
        arms = ('duo290','cap304')
    elif opt.isolated in READER_CONTROLS:
        arms = (READER_CONTROLS[opt.isolated], opt.isolated)
    elif opt.isolated in POLL or opt.isolated in QUANT:
        arms = ('block', *series_for(opt.isolated))
    elif opt.isolated:
        arms = ('block', opt.isolated)
    for arm, row in zip(arms, result, strict=True):
        writer.writerow(dict(arm=arm, **row))


if __name__ == '__main__':
    main()
