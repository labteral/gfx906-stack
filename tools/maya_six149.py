#!/usr/bin/env python3
"""Check the optional gfx906 six-pick combine against pinned Maya, entirely offline.

Pass --maya LOCAL_GIT for the CPU simulation. Add --inputs LOCAL_HIP_INPUTS
--clang /path/to/clang++ to compile and inspect linked device images. No GPU
execution, mailbox visibility, hardware rounding or performance test.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, require
from maya_cpu_offline import public_tree
from maya_hip_build import build_env, headers, hip_flags
from maya_ne143 import ARCH, FIELDS, TARGET, normalized
from maya_q6 import function, part

PATCH = HERE / 'maya-six149.patch'
SOURCE = 'src/ds4/ds4_gguf.cu'
SHA = 'a419af9adeeb6f06b1e6c87a9e010c3a0d686ba9ce49ac8aaa20ac72224d5bd8'
FLAG = 'DS4_TEST_SIX149'


def prepare(tmp, opt, env):
    public_tree(tmp, opt.maya, env, bool(opt.inputs))
    project = tmp / 'maya'
    path = project / SOURCE
    original = path.read_bytes()
    require(hashlib.sha256(original).hexdigest() == SHA, 'unexpected GGUF source')
    patch = PATCH.read_bytes()

    def apply(*args):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *args], input=patch,
               cwd=project, env=env, check=True)

    apply()
    enabled = path.read_bytes()
    apply('-R')
    require(path.read_bytes() == original, 'patch reversal failed')
    return path, original, enabled


def compile_sets(tmp, opt, env, path, enabled):
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    env['PATH'] = str(cc.parent) + os.pathsep + env['PATH']
    require(opt.inputs.is_dir(), 'expected a local HIP input directory')
    hip, _ = hip_flags(cc, headers(tmp, opt.inputs, env), ARCH)
    print(sp.check_output([cc, '--version'], env=env, text=True).splitlines()[0], flush=True)

    def build(label, *flags):
        obj = tmp / (label + '.o')
        print('Compiling ' + label, flush=True)
        sp.run([*hip, *flags, '-cuid=maya_six149', '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                '-c', SOURCE, '-o', obj], cwd=tmp / 'maya', env=env, check=True)
        return obj

    control = build('control')
    path.write_bytes(enabled)
    disabled = build('disabled')
    require(control.read_bytes() == disabled.read_bytes(), 'disabled object changed')
    print('PASS disabled object byte-identical', flush=True)
    build('enabled', '-D' + FLAG + '=1')


def host_refs(tool, obj, wanted):
    # Local HIP handles use .data.rel.ro with x86-64 PC-relative addends of -4.
    symbols = tool('llvm-nm', '-S', obj)
    handles = {int(offset, 16): name for offset, name in re.findall(
        r'^(\w+) 0*8 d (\w+)$', symbols, re.M) if name in wanted}
    text = tool('llvm-objdump', '-r', obj).split('RELOCATION RECORDS FOR [.text]:\n')[1].split('\n\n')[0]
    for label in ('8moe_downE', '19win_experts_combineE', '__hip_module_ctor'):
        start, size = re.search(r'^(\w+) (\w+) [tT] \w*' + label + r'\w*$', symbols, re.M).groups()
        start, size = int(start, 16), int(size, 16)
        lines = [line for line in text.splitlines()[1:] if line and start <= int(line.split()[0], 16) < start + size]
        refs = set()
        for i, line in enumerate(lines):
            m = re.search(r'R_X86_64_PC32\s+\.data\.rel\.ro\+0x(\w+)$', line)
            if m and (name := handles.get(int(m[1], 16) + 4)):
                if label == '__hip_module_ctor':
                    require('__hipRegisterFunction' in lines[i+2], 'unregistered kernel')
                refs.add(name)
        require(refs == wanted, 'missing HIP handle in ' + label)
        if label != '__hip_module_ctor':
            require(any('hipLaunchKernel' in line for line in lines), 'missing launch in ' + label)


def counts(name, body, size, meta):
    require(meta['wavefront_size'] == '64' and meta['max_flat_workgroup_size'] == '128', 'combine geometry')
    ops = re.findall(r'^\s*(\w+)\b.*?// [a-fA-F0-9]+:', body, re.M)

    def n(*prefix):
        return sum(op.startswith(prefix) for op in ops)

    row = dict(code_bytes=size, instructions=len(ops), branches=n('s_branch', 's_cbranch'),
               cndmask=n('v_cndmask'), fma=n('v_fma'), adds=n('v_add_f32'), barriers=n('s_barrier'),
               waits=n('s_waitcnt'), scalar_loads=n('s_load'), vector_loads=n('global_load', 'flat_load'),
               lds_reads=n('ds_read'), lds_writes=n('ds_write'), stores=n('global_store', 'flat_store'),
               **{k: int(meta[k]) for k in FIELDS})
    require(row['barriers'] == row['stores'] == 1 and row['adds'] == 2, 'combine shape')
    if 'six149' in name:
        dest = re.findall(r'^\s*v_fma\w*\s+(v\d+),', body, re.M)
        require(len(dest) == row['fma'] == 6 and len(set(dest)) == 1 and not row['cndmask'], 'six FMAs')
        require(not (row['private_segment_fixed_size'] or row['sgpr_spill_count'] or row['vgpr_spill_count']),
                'unexpected scratch or spill')
    return row


def inspect(tmp, env, label):
    def tool(name, *args):
        return sp.check_output([name, *args], env=env, text=True, cwd=tmp)

    obj = tmp / (label + '.o')
    fat, co = obj.with_suffix('.fat'), obj.with_suffix('.co')
    tool('llvm-objcopy', '--dump-section', '.hip_fatbin=' + str(fat), obj, os.devnull)
    tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets=' + TARGET,
         '--input=' + str(fat), '--output=' + str(co))
    notes = tool('llvm-readobj', '--file-header', '--notes', co)
    require(not tool('llvm-nm', '-u', co).strip(), 'unresolved device symbols')
    for key in ('AMDGPU_HSA', 'AMDGCN_GFX906', 'SharedObject', 'SRAMECC_ON', 'XNACK_OFF'):
        require(key in notes, 'missing ' + key)
    fields = [dict(re.findall(r'^    \.(\w+):\s+(\S+)', block, re.M)) for block in notes.split('  - .args:')[1:]]
    meta = {r['name']: r for r in fields}
    enabled = label == 'enabled'
    wanted = {name for name in meta if 'mx_combine_' in name}
    require(any('mx_combine_kernel' in n for n in wanted) and len(wanted) == 1 + enabled, 'combine inventory')
    if enabled:
        require(any('mx_combine_six149ILi6E' in n for n in wanted), 'missing six-pick kernel')
        host_refs(tool, obj, wanted)

    sections = tool('llvm-readelf', '-WS', co)
    data = co.read_bytes()

    def section(name):
        m = re.search(r'\] \.' + name + r'\s+PROGBITS\s+(\w+) (\w+) (\w+)', sections)
        addr, start, size = (int(x, 16) for x in m.groups())
        return addr, data[start:start+size]

    base, code = section('text')
    ro, const = section('rodata')
    # The existing MX kernels address one anonymous eight-float table via s_getpc.
    table = struct.pack('<8f', 0, 1, 2, 3, 4, 6, 8, 12)
    require(const.count(table) == 1, 'MX table')
    dis = tool('llvm-objdump', '-d', '--no-show-raw-insn', co)
    parts = re.split(r'^[0-9a-f]+ <(\w+)>:\n', dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    digests = {}
    for loc, length, name in re.findall(r'^(\w+) (\w+) T (\w+)$', tool('llvm-nm', '-S', co), re.M):
        pos, size = int(loc, 16) - base, int(length, 16)
        require(0 <= pos < pos+size <= len(code), 'symbol bounds')
        raw = code[pos:pos+size]
        digest = hashlib.sha256(raw).hexdigest()
        fixed = digest
        if 's_getpc_b64' in asm[name]:
            require('mx_mv_kernel' in name or 'mx_set_kernel' in name, 'unexpected table reference')
            fixed = normalized(raw, pos + base, asm[name], ro + const.index(table))
        digests[name] = (digest, fixed)
        if name in wanted:
            row = counts(name, asm[name], size, meta[name])
            print(label, 'six149' if 'six149' in name else 'generic',
                  ' '.join(f'{k}={v}' for k, v in row.items()))
    require(digests.keys() == meta.keys() and len(meta) == len(fields), 'device inventory')
    return digests


def compare_images(tmp, env):
    ref, test = [inspect(tmp, env, label) for label in ('control', 'enabled')]
    extra = test.keys() - ref.keys()
    require(len(extra) == 1 and 'mx_combine_six149' in next(iter(extra)), 'unexpected extra kernels')
    require(all(test[k][1] == v[1] for k, v in ref.items()), 'changed existing device instructions')
    moved = sum(test[k][0] != v[0] for k, v in ref.items())
    print(f'PASS both launch references and registration, {len(ref)-moved} unchanged kernel bodies, '
          f'{moved} with only verified MX table displacements')


def cpu(tmp, env, original, enabled, sanitize):
    src, patched = original.decode(), enabled.decode()
    wait = '__global__ void mx_wait_kernel'
    # Outside the inserted kernel/selector, only the two launch operands and
    # their macro cleanup may change. Includes the sequence wait and fence.
    tail = patched[patched.index(wait):]
    require(patched.startswith(src[:src.index(wait)]) and tail.count('DS4_COMBINE149(c)') == 2 and
            tail.replace('DS4_COMBINE149(c)', 'mx_combine_kernel').replace('\n#undef DS4_COMBINE149\n', '')
            == src[src.index(wait):], 'unexpected change outside combine')
    cxx = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20']

    def fragment(text, flags):
        kernel = part(text, '__global__ void __launch_bounds__(128) mx_combine_kernel', wait)
        # Keep the actual argument packing and both launches. Skip projections
        # and the graph/stream setup. The harness supplies a launch recorder.
        token, window = [part(text[text.index(begin):], '    CombArgs c{};', '    check("'+end+'")')
                         for begin, end in [('void moe_down(', 'moe_down'),
                                            ('bool win_experts_combine(', 'win_experts_combine')]]
        snippet = kernel + """
void launch(const Request& a, bool token) {
    auto sc = &a;
    auto sh_out = a.sh_out;
    auto out = a.out;
    int s = 149;
    if (token) {
""" + token + '} else {\n' + window + '}\n}\n'
        return sp.check_output([*cxx, '-E', '-P', '-x', 'c++', *['-D'+f for f in flags], '-'],
                               input=snippet, env=env, cwd=tmp, text=True)

    hip = ['MAYA_USE_HIP=1', 'MAYA_HIP_WAVE64=1', 'MAYA_HIP_ARCHS="gfx906"']
    opts = hip + [FLAG+'=1']
    device = ['__HIP_DEVICE_COMPILE__=1', '__gfx906__=1']
    ref = fragment(src, hip)
    trial = fragment(patched, opts)
    require('mx_combine_six149' in trial and trial == fragment(patched, opts + device), 'host/device guard')
    off = [opts[:i]+opts[i+1:] for i in range(len(opts))] + [hip+[FLAG+'=0'], hip+[FLAG+'=2']]
    for flags in off:
        require(fragment(patched, flags).split() == ref.split(), 'failed fallback ' + str(flags))

    # A stale gfx906 host definition paired with a different device must fail.
    mismatch = fragment(patched, opts + ['__HIP_DEVICE_COMPILE__=1', '__gfx908__=1'])
    guard = part(mismatch, 'constexpr bool kSix149', 'template <int K>')
    bad = sp.run([*cxx, '-fsyntax-only', '-x', 'c++', '-'], input=guard, text=True, capture_output=True,
                 env=env, cwd=tmp)
    require(bad.returncode and 'target list disagrees' in bad.stderr, 'mismatched target accepted')
    common = function(src, '__device__ __forceinline__ float combine(')
    common += part(src, 'struct CombArgs {', '// grid (n_embd / 128, T)')
    (tmp / 'common.inc').write_text(common)
    with (tmp / 'kernels.inc').open('w') as f:
        for name, body in [('control', ref), ('trial', trial), ('other', fragment(patched, [
                *hip[:2], 'MAYA_HIP_ARCHS="gfx908"', FLAG+'=1'])), ('mixed', fragment(patched, [
                *hip[:2], 'MAYA_HIP_ARCHS="gfx906,gfx908"', FLAG+'=1']))]:
            f.write('namespace ' + name + ' {\n' + body + '\n}\n')
    flags = ['-O2', '-fno-fast-math', '-ffp-contract=off']
    if sanitize:
        flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    sp.run([*cxx, *flags, '-I', tmp, HERE / 'maya_six149.cpp', '-o', 'cpu'], env=env, cwd=tmp, check=True)
    sp.run([tmp / 'cpu'], env=env, cwd=tmp, check=True)
    print(f'PASS {len(off)} preprocessed fallbacks, gfx906 host/device match and target mismatch rejected', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path, help='local pinned Maya Git repository')
    parser.add_argument('--inputs', type=Path, help='local pinned HIP packages, enables linked ISA checks')
    parser.add_argument('--clang', default='clang++', help='HIP compiler with sibling LLVM tools')
    parser.add_argument('--sanitize', action='store_true', help='use ASan and UBSan for the CPU simulation')
    opt = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-six149-') as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        env.update(GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_OPTIONAL_LOCKS='0',
                   CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
        path, original, enabled = prepare(tmp, opt, env)
        cpu(tmp, env, original, enabled, opt.sanitize)
        if opt.inputs:
            compile_sets(tmp, opt, env, path, enabled)
            compare_images(tmp, env)


if __name__ == '__main__':
    main()
