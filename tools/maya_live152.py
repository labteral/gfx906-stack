#!/usr/bin/env python3
"""Check grouped IQ Q8_K row selection on the pinned public rank131 tree.

Use --maya LOCAL_GIT for CPU simulation, --wave222 for single-wave conversion,
and optionally --inputs LOCAL_HIP_INPUTS
--clang /path/to/clang++ for linked gfx906 ISA. No downloads or GPU execution.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, require
from maya_cpu_offline import public_tree
from maya_hip_build import headers, hip_flags
from maya_lane145 import tool_chain
from maya_ne143 import ARCH, TARGET, FIELDS, normalized
from maya_q6 import function, part
from maya_six149 import SHA, SOURCE

PATCH = HERE / 'maya-live152.patch'
FLAG = 'DS4_TEST_LIVE152'
WAVE = 'DS4_TEST_WAVE222'


def prepare(tmp, opt, env):
    public_tree(tmp, opt.maya, env, True)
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
    require(path.read_bytes() == original, 'failed reversal')
    if opt.wave222:
        apply()
        require(path.read_bytes() == enabled, 'live reapplication')
        (tmp / 'parent.cu').write_bytes(enabled)
        patch = (HERE / 'maya-wave222.patch').read_bytes()
        require(sp.check_output(['git', 'apply', '--no-index', '--numstat', '-'], input=patch, cwd=project,
                                env=env).decode().split()[2:] == [str(SOURCE)], 'wave patch scope')
        apply()
        trial = path.read_bytes()
        apply('-R')
        require(path.read_bytes() == enabled, 'wave reversal')
        apply()
        require(path.read_bytes() == trial, 'wave reapplication')
        enabled = trial
        path.write_bytes(original)
    return path, original.decode(), enabled.decode()


def build(tmp, opt, env, cc, path, enabled):
    require(opt.inputs.is_dir(), 'need a local HIP input directory')
    hip, _ = hip_flags(cc, headers(tmp, opt.inputs, env), ARCH)
    print(sp.check_output([cc, '--version'], env=env, text=True).splitlines()[0], flush=True)

    def compile_obj(label, *flags):
        obj = tmp / (label + '.o')
        print('Compiling ' + label, flush=True)
        sp.run([*hip, *flags, '-cuid=maya_live152', '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                '-c', SOURCE, '-o', obj], env=env, cwd=tmp / 'maya', check=True)
        return obj

    ref = compile_obj('control')
    if opt.wave222:
        path.write_bytes((tmp / 'parent.cu').read_bytes())
        parent = compile_obj('live', '-D' + FLAG + '=1')
    path.write_text(enabled)
    require(compile_obj('disabled').read_bytes() == ref.read_bytes(), 'disabled object changed')
    print('PASS disabled object byte-identical', flush=True)
    if opt.wave222:
        require(compile_obj('parent', '-D' + FLAG + '=1').read_bytes() == parent.read_bytes(),
                'changed live152 object')
        print('PASS live152 object byte-identical', flush=True)
    compile_obj('enabled', '-D' + (WAVE if opt.wave222 else FLAG) + '=1')


def support(tmp, src):
    project = tmp / 'maya'
    ds = project / 'src/ds4'
    inc = project / 'include/maya/kernels'
    ex, glm = [(inc / name).read_text() for name in ('exl3.hpp', 'glm_fast.hpp')]
    gf = (project / 'src/kernels/cuda/glm_fast.cu').read_text()
    gg, iq, impl = [(ds / name).read_text() for name in ('ds4_gguf.cuh', 'ds4_iq.cuh', 'ds4_iq.cu')]
    # Verify the plan producer, launch order and the only IQ scratch reads.
    route = part((ds / 'ds4_model.cu').read_text(), 'pcie::stream_fetch_win(ln_pull', 'if (mi == 0) st.experts')
    pos = 0
    for marker in ('d.plan_ptr, T, LD.blocks, s)', 'mw.plan_ptr = d.plan_ptr;', 'mw.T = T;', 'mw.k = l.k_exp;',
                   'gf::moe_win_group(mw, s)', 'wa.plan_ptr = d.plan_ptr;', 'wa.T = T;', 'wa.k = l.k_exp;',
                   'gg::win_experts(wa, s)'):
        pos = route.index(marker, pos) + len(marker)
    require('bool par = false' in function_decl(glm, 'void moe_win_group('), 'grouping default')
    down = function(impl, '__global__ void __launch_bounds__(kThreads) down_kernel(')
    require('a.grp_ent[mm + threadIdx.x]' in down and 'if (i < ne)' in down and
            'a.hq + (size_t) es[i] * a.n_ff' in down and down.count('a.hd[(size_t) es[i] * nsb') == 2 and
            impl.count('a.hq') == 1 and impl.count('a.hd') == 2, 'unexpected IQ down reader')
    require('a.h[(size_t) es[i] * a.n_ff + row]' in impl, 'gate row layout')
    pieces = [
        'namespace x3 {', function(ex, 'struct ExpertLayout {') + ';',
        part(ex, 'constexpr int kMaxClasses', 'bool mixed_supported('), function(ex, 'struct WinArgs {') + ';', '}',
        'namespace iq {', part(iq, 'constexpr int kQ2_K', '/// Whether the routed experts'),
        function(iq, 'struct Args {') + ';', function(impl, '__device__ __forceinline__ bool group('), '}',
        function(glm, 'struct MoeWin {') + ';', function_decl(glm, 'constexpr int kMaxMvCols'),
        function_decl(glm, 'constexpr int kMaxWinTokens'), function_decl(gf, 'constexpr int kWinEnt = kMaxWinTokens'),
        function(gf, '__global__ void moe_win_group_kernel('),
        function_decl(src, 'constexpr int kMaxEnt'), function_decl(gg, 'constexpr int kFmtMXFP4'),
        function_decl(gg, 'constexpr int kTypeMXFP4'), part(gg, 'inline int expert_type(', 'inline bool mx_experts('),
        part(src, 'bool mx_role(', '// a layer\'s low-bit gate / up')]
    (tmp / 'support.inc').write_text('\n'.join(pieces))


def function_decl(src, start):
    return part(src, start, ';') + ';'


def cpu(tmp, env, original, enabled, sanitize, wave=False):
    support(tmp, original)
    cxx = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20']

    def split(src):
        quant = part(src, '__device__ __forceinline__ int q8k_nearest(', '// 8 E2M1 codes')
        site = part(src, '    // (rows of picks not on the device: unused)', '    if (mx_d) launch_groups<DownK>')
        math = part(quant, '    const size_t at =', '\n}')
        fixed = src.replace(quant, '').replace(site, '')
        unit = (part(quant, '__device__ __forceinline__ int q8k_nearest(', '// DS4_LANE_PARITY') +
                quant[quant.index('void iq_act_quant('):] +
                'void dispatch(const x3::WinArgs& a, Scratch* sc, cudaStream_t s) {\n'
                '    const bool mx_d = mx_role(a.lay, false);\n' + site + '}\n')
        return unit, (fixed, math)

    before, keep = split(original)
    after, kept = split(enabled)
    require(keep == kept, 'changed arithmetic, other callers or wait/combine path')

    def preprocess(text, flags):
        return sp.check_output([*cxx, '-E', '-P', '-x', 'c++', *['-D'+f for f in flags], '-'],
                               input=text, cwd=tmp, env=env, text=True)

    switch = WAVE if wave else FLAG
    hip = ['MAYA_USE_HIP=1', 'MAYA_HIP_WAVE64=1', switch+'=1']
    opts = hip + ['MAYA_HIP_ARCHS="gfx906"']
    ref, host_part = preprocess(before, []), preprocess(after, opts)
    active = preprocess(after, opts+['__HIP_DEVICE_COMPILE__', '__gfx906__'])
    if wave:
        # Only the intrinsic helper and the arithmetic are absent in the host pass.
        helper = function(active, '__device__ __forceinline__ int xor222(')
        device_math = part(active, '    const int lane = threadIdx.x, j =', '\n}')
        require('pdl_launch(q8k_wave222<2304>' in active and
                active.replace(helper, '').replace(device_math, '').split() == host_part.split(),
                'host/device wave dispatch')
        parent, _ = split((tmp / 'parent.cu').read_text())
        live_opts = hip[:2]+[FLAG+'=1', opts[-1]]
        require(preprocess(parent, live_opts).split() == preprocess(after, live_opts).split(),
                'parent dispatch drift')
    else:
        require('q8k_live152' in active and active == host_part, 'host/device disagreement')
    off = [opts[:i]+opts[i+1:] for i in range(len(opts))]
    off += [hip[:2]+[switch+'='+v, opts[-1]] for v in ('0', '2')]
    for flags in off:
        require(preprocess(after, flags).split() == ref.split(), 'fallback changed ' + str(flags))
    mismatch = preprocess(after, opts + ['__HIP_DEVICE_COMPILE__', '__gfx908__'])
    guard = part(mismatch, 'constexpr bool kLive152', '__device__ __forceinline__ void q8k_row152')
    bad = sp.run([*cxx, '-fsyntax-only', '-x', 'c++', '-'], input=guard, text=True, capture_output=True,
                 env=env, cwd=tmp)
    require(bad.returncode and 'target list disagrees' in bad.stderr, 'mismatched target accepted')
    # Make the original block and the extracted row suspend at the real
    # shuffles/barriers. Forward the coroutine handle through the wrappers.
    with (tmp / 'kernels.inc').open('w') as f:
        for name, body in [('control', ref), ('trial', active),
                           ('other', preprocess(after, hip+['MAYA_HIP_ARCHS="gfx908"'])),
                           ('mixed', preprocess(after, hip+['MAYA_HIP_ARCHS="gfx906,gfx908"']))]:
            body = body.replace('void __launch_bounds__(256)', 'Task').replace('void q8k_row152(', 'Task q8k_row152(')
            body = re.sub(r'(?m)^\s+q8k_row152\(', r'\n    return q8k_row152(', body).replace('return;', 'return {};')
            if wave and name != 'control':
                body = body.replace('void __launch_bounds__(64)', 'Task')
                if name == 'trial':
                    body = body.replace('int xor222(int value,', 'Exchange<int> xor222(int value,')
                    body = body.replace('__builtin_amdgcn_ds_swizzle', 'swizzle222')
                    body = body.replace('__builtin_amdgcn_mov_dpp', 'dpp222')
                    body = body.replace('__builtin_amdgcn_readlane', 'co_await read222')
                    first, rest = body.split('Task q8k_wave222(')
                    require(rest.count('xor222(') == 3 and rest.count('co_await read222(') == 2, 'lane operations')
                    rest = rest.replace('xor222(', 'co_await xor222(').replace('return {};', 'co_return;', 1)
                    body = first + 'Task q8k_wave222(' + rest
                else:
                    # The host-only architecture variants must never select this kernel.
                    stub = function(body, 'Task q8k_wave222(')
                    body = body.replace(stub, stub[:stub.index('{')] + '{ std::abort(); }\n')
            f.write('namespace '+name+' {\n'+body+'\n}\n')
    flags = ['-O2', '-fno-fast-math', '-ffp-contract=off']
    if wave:
        flags.append('-DTEST_WAVE222=1')
    if sanitize:
        flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    sp.run([*cxx, *flags, '-I', tmp, HERE / 'maya_live152.cpp', '-o', 'cpu'], check=True, env=env, cwd=tmp)
    for value in (None, '0', '1'):
        run_env = env if value is None else dict(env, DS4_IQ_Q8K=value)
        sp.run([tmp / 'cpu'], env=run_env, cwd=tmp, check=True)
    print(f'PASS {len(off)} off guards, source order, IQ readers and patch reversal', flush=True)


def host(tool, obj, kernel):
    syms = tool('llvm-nm', '-S', obj)
    ptr = int(re.search(r'^(\w+) 0*8 d ' + kernel + '$', syms, re.M)[1], 16)
    # x86_64 local HIP handles have a PC-relative -4 relocation addend.
    reloc = tool('llvm-objdump', '-r', obj)
    text = part(reloc, 'RELOCATION RECORDS FOR [.text]:\n', '\n\n').splitlines()[2:]
    for entry, call in [('11win_expertsE', 'pdl_launchIJPKfPaPfPKy'), ('__hip_module_ctor', '__hipRegisterFunction')]:
        start, size = re.search(r'^(\w+) (\w+) [tT] \w*'+entry+r'\w*$', syms, re.M).groups()
        start = int(start, 16)
        lines = [line for line in text if start <= int(line.split()[0], 16) < start + int(size, 16)]
        ref = next(i for i, line in enumerate(lines) if line.endswith(f'.data.rel.ro+0x{ptr-4:x}'))
        require(any(call in line for line in lines[ref+1:ref+4]), 'missing host reference ' + call)
    require('hipLaunchKernel' in part(reloc, 'RELOCATION RECORDS FOR [.text._ZN4maya3ds410pdl_launchIJPKfPaPfPKy',
                                     '\n\n'), 'missing HIP launch')


def report(body, meta, size, live, wave=False):
    fields = dict(re.findall(r'^    \.(\w+):\s+(\S+)', meta, re.M))
    ops = re.findall(r'^\s*(\w+)\b.*?// [a-fA-F0-9]+:', body, re.M)

    def n(*prefix):
        return sum(op.startswith(prefix) for op in ops)

    abi = re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)', meta)
    want = [('0', '8'), ('8', '8'), ('16', '8'), ('24', '8')] if live else [
        ('0', '8'), ('8', '8'), ('16', '4'), ('24', '8'), ('32', '8')]
    require(abi == want and int(fields['kernarg_segment_size']) == (32 if live else 40), 'argument ABI')
    require(fields['max_flat_workgroup_size'] == ('64' if wave else '256') and fields['wavefront_size'] == '64',
            'block/wave')
    row = dict(code_bytes=size, instructions=len(ops), branches=n('s_branch', 's_cbranch'),
               barriers=n('s_barrier'), waits=n('s_waitcnt'), scalar_loads=n('s_load'),
               vector_loads=n('global_load', 'flat_load'), stores=n('global_store', 'flat_store'),
               **{k: int(fields[k]) for k in FIELDS})
    require(row['stores'] == 2 and (row['barriers'], row['group_segment_fixed_size']) ==
            ((0, 0) if wave else (2, 64)), 'quant shape')
    if wave:
        require(n('global_load_dwordx4') == row['vector_loads'] == 1 and n('global_store_dword') == 2,
                'packed vector access')
        require(n('v_mov_b32_dpp') == 6 and n('ds_swizzle_b32') == 4 and not n('ds_bpermute_b32') and
                body.count('quad_perm:[2,3,0,1]') == 4 and body.count('quad_perm:[1,0,3,2]') == 2 and
                body.count('swizzle(SWAP,4)') == 4, 'in-wave transpose or reduction')
        lanes = re.findall(r'v_readlane_b32 \w+, \w+, (\d+)', body)
        require(list(map(int, lanes)) == list(range(0, 64, 8)) and n('v_div_fixup_f32') == 2,
                'signed group winners or scales')
    require(not (row['sgpr_spill_count'] or row['vgpr_spill_count'] or row['private_segment_fixed_size']), 'scratch')
    if live:
        require(re.findall(r'\.actual_access:\s+(\w+)', meta) ==
                ['read_only', 'write_only', 'write_only', 'read_only'], 'pointer access')
        # The null-plan path jumps straight to s_endpgm before activation reads or barriers.
        prefix = re.split(r'\n\s*(?:global_|flat_|ds_|s_barrier)', body)[0]
        dest = re.search(r's_cbranch_scc1 .*?\+0x([0-9a-f]+)>', prefix)
        require('s_load_dwordx2' in prefix and 's_cmp_eq_u64' in prefix and dest and
                int(dest[1], 16) == size-4 and ops[-1] == 's_endpgm', 'missing uniform bypass')
    print('wave222' if wave else 'live152' if live else 'generic', ' '.join(f'{k}={v}' for k, v in row.items()))
    return row


def image(tool, tmp, label, rows=None):
    obj = tmp / (label + '.o')
    fat, co = obj.with_suffix('.fat'), obj.with_suffix('.co')
    tool('llvm-objcopy', '--dump-section', '.hip_fatbin=' + str(fat), obj, os.devnull)
    tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets='+TARGET,
         '--input='+str(fat), '--output='+str(co))
    notes = tool('llvm-readobj', '--file-header', '--notes', co)
    require(not tool('llvm-nm', '-u', co).strip(), 'unresolved device symbols')
    for key in ('AMDGPU_HSA', 'AMDGCN_GFX906', 'SharedObject', 'SRAMECC_ON', 'XNACK_OFF'):
        require(key in notes, 'missing ' + key)
    meta = {re.search(r'^    \.name:\s+(\w+)$', m, re.M)[1]: m
            for m in notes.split('amdhsa.target:')[0].split('  - .args:')[1:]}
    data = co.read_bytes()
    sections = tool('llvm-readelf', '-WS', co)

    def section(name):
        m = re.search(r'\] \.' + name + r'\s+PROGBITS\s+(\w+) (\w+) (\w+)', sections)
        addr, start, size = (int(x, 16) for x in m.groups())
        return addr, data[start:start+size]

    base, code = section('text')
    ro, const = section('rodata')
    table = struct.pack('<8f', 0, 1, 2, 3, 4, 6, 8, 12)
    require(const.count(table) == 1, 'MX table')
    dis = tool('llvm-objdump', '-d', '--no-show-raw-insn', co)
    parts = re.split(r'^[0-9a-f]+ <(\w+)>:\n', dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    inventory = {}
    for loc, length, name in re.findall(r'^(\w+) (\w+) T (\w+)$', tool('llvm-nm', '-S', co), re.M):
        pos, size = int(loc, 16)-base, int(length, 16)
        require(0 <= pos < pos+size <= len(code), 'symbol bounds')
        raw = code[pos:pos+size]
        digest = hashlib.sha256(raw).hexdigest()
        fixed = digest
        if 's_getpc_b64' in asm[name]:
            require('mx_mv_kernel' in name or 'mx_set_kernel' in name, 'unexpected table reference')
            fixed = normalized(raw, pos+base, asm[name], ro+const.index(table))
        inventory[name] = (digest, fixed, meta[name])
        if 'q8k_live152' in name or 'q8k_wave222' in name:
            host(tool, obj, name)
            row = report(asm[name], meta[name], size, True, 'q8k_wave222' in name)
            if rows is not None:
                rows.append(dict(case=label, **row, sha256=digest))
        if 'q8k_quant_kernel' in name and label == 'control':
            row = report(asm[name], meta[name], size, False)
            if rows is not None:
                rows.append(dict(case=label, **row, sha256=digest))
    require(inventory.keys() == meta.keys() and any('q8k_quant_kernel' in n for n in meta), 'kernel inventory')
    return inventory


def inspect(tool, tmp, wave=False):
    rows = []
    a = image(tool, tmp, 'control', rows)
    if wave:
        parent = image(tool, tmp, 'live', rows)
        require(len(parent) == len(a) + 1 and all(parent[k][1:] == v[1:] for k, v in a.items()),
                'live152 control drift')
    b = image(tool, tmp, 'enabled', rows)
    extra = b.keys() - a.keys()
    kernel = 'q8k_wave222' if wave else 'q8k_live152'
    require(len(extra) == 1 and kernel+'ILi2304EEEvPKfPaPfPKy' in next(iter(extra)), 'new kernel ABI')
    require(all(b[k][1:] == v[1:] for k, v in a.items()), 'changed original instructions or metadata')
    moved = sum(b[k][0] != v[0] for k, v in a.items())
    print(f'PASS linked gfx906, host launch/registration, {len(a)-moved} unchanged bodies, '
          f'{moved} with only verified MX table displacements')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--inputs', type=Path, help='local pinned HIP packages, enables linked ISA checks')
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true', help='ASan and UBSan on the CPU harness')
    parser.add_argument('--wave222', action='store_true', help='add the single-wave Q8_K patch after live152')
    opt = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-live152-') as name:
        tmp = Path(name).resolve()
        env, cc, tool = tool_chain(opt, tmp)
        env.update(GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_OPTIONAL_LOCKS='0',
                   CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
        path, original, enabled = prepare(tmp, opt, env)
        cpu(tmp, env, original, enabled, opt.sanitize, opt.wave222)
        if opt.inputs:
            build(tmp, opt, env, cc, path, enabled)
            rows = inspect(tool, tmp, opt.wave222)
            if opt.wave222:
                with (HERE.parent / 'docs/data/maya-wave222.csv').open() as f:
                    require(list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in rows],
                            'wave222 resource table')


if __name__ == '__main__':
    main()
