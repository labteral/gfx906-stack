#!/usr/bin/env python3
"""Offline check of the gfx906 Q4 Lite odd-window GR overlay on Strata through 0067.

Use --strata with the local public Git repository. --inputs and --clang add
Linux host + linked HIP builds from cached inputs. No engine or GPU execution.
For an isolated build define STRATA_TEST_ODD201=1 for both translation units.
Set STRATA_GFX906_ODD201=1 before graph capture and leave STRATA_GR_DOWN_TG
unset. Restart with the former unset for control, or reverse and rebuild.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import qwen4_single189 as q
from qwen4_offline import CUDA, between, replace, require, run

PATCH = Path(__file__).with_suffix('.patch')
API = q.h.FUSED
VERIFY = q.head.VERIFY
GR = CUDA/'fused_gr.cu'
FINITE = q.h.INCLUDE/'kernels/q8_1_finite.hpp'
BASE = {API: '849f12577bb977753975965fced9db6a2cebd94c', VERIFY: q.head.BLOBS[VERIFY],
        GR: 'fa72f82a2d94addff0bbf6c097e175d671556d71'}
EXTRA = {**BASE, FINITE: '81022bb30c8f386abcc1b3c1ce5097bd47518ced',
         q.h.INCLUDE/'core/geometry.hpp': '7d24bf8820e2392ef8f68191b467c075d9e731c9',
         q.h.INCLUDE/'core/geometries/q4_lite.hpp': '03506df5b9074b6ce92a14d11447fffe742495eb',
         q.h.INCLUDE/'core/weights.hpp': '4ee1991a2bf666851d6071a72a065a5eeed74f31',
         q.h.WINDOW: q.h.UPSTREAM[q.h.WINDOW]}
TRIAL = {API: '623fa23513f241758c68f8147c1e04e57589dbb7', VERIFY: '4c63670231c593328ac389acbb3e42936a6e8d51',
         GR: 'ae7d5ee8fb6fb1f99d796386ced355fa5c0f8192'}
FLAG = 'STRATA_GFX906_ODD201'
DEFINE = '-DSTRATA_TEST_ODD201=1'
fn = q.function


def restore(src, work, env):
    with scoped.dict(q.head.BLOBS, EXTRA):
        q.head.restore(src, work, env)
    data = PATCH.read_bytes()
    stats = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='scope')
    require([Path(line.split()[2]) for line in stats.decode().splitlines()] == list(BASE), 'overlay scope')

    def apply(reverse=False):
        run(work, ['git', 'apply', '--no-index', '--whitespace=error-all', *(['-R'] if reverse else []), '-'],
            data=data, stage='reverse' if reverse else 'apply')
        require({p: q.h.blob(work/p) for p in BASE} == (BASE if reverse else TRIAL), 'wrong tree')

    old = {p: (work/p).read_text() for p in BASE}
    apply()
    new = {p: (work/p).read_text() for p in BASE}
    apply(True)
    require(all((work/p).read_text() == old[p] for p in BASE), 'inexact reversal')
    for p, tag in ((API, 'struct FusedGrArgs {'), (GR, 'struct GrMulti {'),
                   (GR, 'bool fused_gr_read_multi('), (GR, 'int down_tg(')):
        require(fn(old[p], tag) == fn(new[p], tag), 'layout or fallback drift')
    narrow = fn((work/q.head.NARROW).read_text(), 'bool gfx906_narrow_hc_read(')
    require('if (!use || T < 1 || T > 4 ||' in narrow, 'narrow path now takes odd reads')
    # The existing slice still owns argument validation and all paths which
    # run before launch_multi, including Q8, RDNA, V3 and STRATA_GR_SPLIT.
    def fallbacks(text):
        return between(text, '    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr)',
                       '    // the default read (STRATA_GR_V3 unset)')
    require(fallbacks(old[GR]) == fallbacks(new[GR]), 'changed early dispatch')
    require('return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, true);'
            in fn(new[GR], 'bool fused_gr_read_odd201(') and
            'launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0, true, solo_odd201);' in new[GR],
            'missing single-window argument')
    return old, new, apply


def body(text):
    return text[text.index('{')+1:text.rindex('}')]


def check_publication(src):
    # Host replay serializes the phases. Guard the waits and fences in the
    # actual source independently of that deliberately simple memory model.
    kernel = fn(src[src.index('// gfx906 (STRATA_GFX906_GR_ONE, default on)'):], 'template <int TG>')
    down = fn(src, 'void gr_down_staged_body(')
    def ordered(code, *events):
        pos = 0
        for event in events:
            i = code.find(event, pos)
            require(i>=0, 'missing or misplaced publication step '+event)
            pos = i + len(event)
    ordered(down, '__hip_atomic_load(wait_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < wait_target',
            '__syncthreads();', '__threadfence();', 'stage_htile(m, T, 0,')
    ordered(kernel, 'atomicAdd(&cnt[0], 1u)', '__syncthreads();', 'int tk = s_ticket;',
            'gr_norm_split_fast_body(', '__threadfence();', '__syncthreads();', 'atomicAdd(&cnt[3], 1u)',
            'gr_down_staged_body<TG>(', '__threadfence();', '__syncthreads();', 'atomicAdd(&cnt[1], 1u)',
            '__hip_atomic_load(&cnt[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) n_down',
            '__syncthreads();', '__threadfence();', 'm.a[j].rs + c', 'm.a[i / LR].lo + i % LR',
            '__syncthreads();', 'gr_q8_tail(m, d0);', '__syncthreads();', 'atomicAdd(&cnt[2], 1u)',
            *(f'atomicExch(&cnt[{i}], 0u)' for i in (1,2,3,0)))


def host(src, trial):
    # Keep the real dispatch up to the end of the gfx906 one-launch branch.
    text = between(src, 'void launch_multi(', '\n#if STRATA_GR_FAST_BUILD')
    text, count = re.subn(r'gr_read_one_kernel<(\d)><<<(.+?)>>>\(', r'record<\1>(\2, ', text)
    require(count == (4 if trial else 3), 'unexpected one-launch selection')
    return (fn(src, 'static bool odd201_ready(') if trial else '') + '\n' + text + '\n}\n'


def lanes(src):
    # Inline reductions in their caller so that shuffles suspend that lane.
    # Run each nested collective as a complete block through gfx906_lanes.hpp.
    warp = body(fn(src, 'float warp_sum(float v)')).split('return v;')[0]
    norm = fn(src, 'void gr_norm_split_fast_body(')
    norm = replace(norm, 'const float v = warp_sum(ss);', 'float v = ss;'+warp)
    norm = replace(norm, 'void gr_norm_split_fast_body(', 'Lane norm_lane(')
    down = fn(src, 'void gr_down_staged_body(')
    down = src[src.rindex('template <int MAX_T', 0, src.index(down)):src.index(down)] + down
    down = replace(down, 'void gr_down_staged_body(', 'Lane down_lane(')
    down = replace(down, 's[k] = warp_sum(acc[k]);', '{ float v = acc[k];'+warp+'s[k] = v; }')
    down = replace(down, 'if (inject_block) {', 'check_store(k0 + k, row, inject_block, lane);\n            if (inject_block) {')
    tail = fn(src, 'template <int BLOCKS_PER_Q8 = 2>')
    tail = replace(tail, 'void gr_q8_tail_n(', 'Lane tail_lane(').replace('return;', 'co_return;')
    kernel = fn(src[src.index('// gfx906 (STRATA_GFX906_GR_ONE, default on)'):], 'template <int TG>')
    # Issue physical blocks separately to replay completions out of ticket order.
    issue = between(kernel, '    __shared__ int s_ticket;', '    __syncthreads();')
    issue = 'int issue(unsigned* cnt) {\n'+issue+'    return s_ticket;\n}'
    kernel = ('template <int TG> Lane one(const GrMulti& m, unsigned* cnt, int n_norm, int n_down, int n_up, '
              'int s_ticket, float4* dyn) {\n'+kernel[kernel.index('    int tk = s_ticket;'):])
    xor8 = body(fn(src, 'float xor8(float v)')).split('return v;')[0]
    kernel = replace(kernel, 'const float s = xor8((p0 + p2) + (p1 + p3));',
                     'float v = (p0 + p2) + (p1 + p3);'+xor8+'const float s = v;')
    kernel = replace(kernel, 'gr_q8_tail(m, d0);',
                     '{ __syncthreads(); collective([&] { return tail_lane(m, d0); }); }')
    kernel = kernel.replace('return;', 'co_return;')
    return '\n'.join((norm, down, tail, issue, '#include "nested.inc"', kernel)).replace('__shared__ ', 'static ')


def extract(work, old, new):
    def save(name, value):
        (work/(name+'.inc')).write_text(value+'\n')
    src = old[GR]
    verify = fn(new[VERIFY], 'bool Verifier::record_window(')
    require('const size_t ncnt = (size_t) (g.n_embd / 32) + 16;' in new[VERIFY] and
            'cudaMemset(qcnt_, 0, sizeof(unsigned) * ncnt)' in new[VERIFY] and
            'a.one_cnt = qcnt_ + N / 32 + 8;' in verify and
            verify.index('fused_gr_read_persist(fa, n, cs)') < verify.index('return fused_gr_read_odd201(') <
            verify.index('return fused_gr_read_multi(fa, n,'), 'verifier or counter layout')
    gate = between(verify, '    const int G = ', '    // Pipelined windows must wait')
    gate += between(verify, '            if (solo_odd201 &&', '                return fused_gr_read_odd201(')
    save('gate', gate+'                return true;\n    return false;')
    # The original slice owns shared-weight validation and q8 eligibility.
    prefix = between(new[GR], '    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr)', '    cudaStream_t st =')
    save('slice', prefix+'    return m;')
    require('x.w_inject != a[0].w_inject' in prefix and 'x.w_down != a[0].w_down' in prefix and
            'x.w_up != a[0].w_up' in prefix and 'x.w_norm != a[0].w_norm' in prefix, 'weight identity')
    save('geometry', '\n'.join(re.findall(r'^constexpr int (?:N|HC|D|LR|THREADS|WARPS|DOWN_BLOCKS|UPM_COLS|UPM_BLOCKS|'
                                       r'kHcPlain|H_TILE|HQ|N_HTILES) = .*$', src, re.M))+'\n'+fn(src,'struct GrMulti {')+';')
    norm = fn(src, 'bool norm_fast_on()')
    norm = norm[:norm.index('    static int per_dev')]+'#endif\n}'
    save('selectors', '\n'.join([norm, *(fn(src, tag) for tag in (
        'int down_tg(', 'bool gr_one_on() {', 'bool gr_up_wide_on() {', 'static bool gr_fast() {', 'int env_variant()',
        'int down_chunk(bool staged, int* tile_out) {', 'int fused_gr_variant() {'))]))
    save('primitives', '\n'.join([
        between(src, 'struct Bf16x8 {', '// STRATA_HC_Q8: a weight chunk'),
        replace(between(src, '__device__ __forceinline__ void cp_async16(', '// `dot8` with its 8 activations'),
                'void* smem, const void* gmem) {', 'void* smem, const void* gmem) { check_copy(smem, gmem);'),
        fn(src, 'void stage_htile('),
        between(src, '__device__ __forceinline__ float sigmoidf_(', '// 8 bf16 packed'),
        between((work/FINITE).read_text(), 'constexpr float kHalfMax', '}  // namespace strata::kernels'),
        between(src, 'struct GrQ81 {', 'template <int BLOCKS_PER_Q8 = 2>')]))
    nested = """
void gr_norm_split_fast_body(const GrMulti& m, int bx, int by) {
    collective([&] { return norm_lane(m, bx, by); });
}
template <int T, bool Zero = false>
void gr_down_staged_body(const GrMulti& m, int bx, int by, float4* buf, unsigned* cnt, unsigned target) {
    if (threadIdx.x == 0) check_tile(m, bx, by, T, cnt, target);
    collective([&] { return down_lane<T, Zero>(m, bx, by, buf, cnt, target); });
}
"""
    for label, sources in (('control',old), ('trial',new)):
        check_publication(sources[GR])
        wrappers = nested if label == 'trial' else replace(nested, 'down_lane<T, Zero>', 'down_lane<T>')
        value = replace(lanes(sources[GR]), '#include "nested.inc"', wrappers)
        save(label, host(sources[GR], label == 'trial')+value)


def simulate(work, sanitize):
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    cxx = os.environ.get('CXX', 'clang++')
    env = {k:v for k,v in os.environ.items() if not k.startswith('STRATA_')}
    env['TMPDIR'] = str(work)
    sp.run([cxx, '-std=c++20', '-O2', '-ffp-contract=off', '-fno-strict-aliasing', '-DSTRATA_VERIFY_MAX_T=64',
            '-Igeo', '-Iengine/include', '-I.', *flags, PATCH.with_suffix('.cpp'), '-o', 'check'],
           cwd=work, env=env, check=True)
    cases = [({} if value is None else {FLAG:value}, value == '1') for value in (None, '', '0', '10', '01', '1')]
    cases.extend(({FLAG:'1', 'STRATA_GR_DOWN_TG':value}, False) for value in ('', '0', '1', '2', '3', '-1', 'bad'))
    cases.extend(({FLAG:'1', key:value}, False) for key,value in (
        ('STRATA_GFX906_GR_ONE','0'), ('STRATA_GR_FAST','0'), ('STRATA_GR_NORM_FAST','0'),
        ('STRATA_NO_MULTI_GR','1'), ('STRATA_HC_SPLIT','0'), ('STRATA_HC_SPLIT','1')))
    for settings, enabled in cases:
        sp.run(['./check', 'active' if enabled else 'fallback'], cwd=work, env={**env, **settings}, check=True)
    print('PASS ', len(cases), 'independent environments, window/weight/launch gates and ordinary calls', flush=True)
    sp.run(['./check', 'math'], cwd=work, env={**env, FLAG:'1'}, check=True)


def normalized_split(tool, co, name):
    """Check that the only altered word in each K-split kernel still addresses g_gr_part."""
    symbols = tool('llvm-nm', '-S', co)
    part, = re.findall(r'^(\w+) \w+ b \S+g_gr_partE$', symbols, re.M)
    (start, size), = re.findall(r'^(\w+) (\w+) T '+re.escape(name)+r'$', symbols, re.M)
    addr, offset = re.search(r'\] \.text\s+PROGBITS\s+(\w+) (\w+)', tool('llvm-readelf','-WS',co)).groups()
    pos = int(start,16) - int(addr,16) + int(offset,16)
    code = bytearray(co.read_bytes()[pos:pos+int(size,16)])
    asm = tool('llvm-objdump', '-d', '--mcpu=gfx906', '--disassemble-symbols='+name, co)
    (pc, word), = re.findall(r's_getpc_b64[^\n]+\n\s*s_add_u32 [^\n]+// (\w+): \w+ (\w+)', asm)
    require(int(pc,16)+int(word,16) == int(part,16), 'K-split reference target')
    literal = int(pc,16)-int(start,16)+4
    require(code[literal:literal+4] == int(word,16).to_bytes(4, 'little'), 'K-split literal')
    code[literal:literal+4] = bytes(4)
    return code


def build(tmp, work, env, cc, inputs, apply):
    from maya_ack177 import fetch_records

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    version = tool(cc.name,'--version').splitlines()[0]
    linker = sp.check_output(['ld.lld','--version'], env=env, text=True)
    require('clang version 23.1.8' in version and 'LLD 23.1.8' in linker, 'expected LLVM and LLD 23.1.8')
    device, host = q.head.flags(q.hip.headers(tmp,inputs,env))
    plan = sp.run([cc,*device,'-###','-c',GR], cwd=work, env=env, check=True, stderr=sp.PIPE, text=True).stderr
    for bc in ('ockl.bc', 'ocml.bc', 'oclc_isa_version_906.bc', 'oclc_wavefrontsize64_on.bc'):
        require(str(tmp/'headers'/q.hip.DEVICE/bc) in plan, 'missing '+bc)
    print('PASS  nine cached inputs, gfx906 wave64,', version, flush=True)

    def objects(label):
        enabled = label == 'trial'
        units, names = {}, {}
        for src, opts in ((VERIFY,host), (GR,[*device,'-cuid=qwen4_odd201'])):
            obj = work/(src.stem+'.o')
            sp.run([cc,*opts,*([DEFINE] if enabled else []),'-Wno-deprecated-declarations','-Wno-unused-value',
                    '-Wno-cuda-compat','-Wno-pass-failed','-Wno-inconsistent-missing-override','-Wno-format',
                    '-c',src,'-o',obj], check=True, env=env, cwd=work)
            require('elf64-x86-64' in tool('llvm-readobj','-h',obj), 'Linux host')
            units[src] = obj.read_bytes()
            names[src] = tool('llvm-nm',obj)
            require(('fused_gr_read_odd201' in names[src]) == enabled, 'host activation')
        require((FLAG.encode()+b'\0' in units[VERIFY]) == enabled, 'environment gate')
        for name in ['fused_gr_read_multi','fused_gr_read_persist']+(['fused_gr_read_odd201'] if enabled else []):
            ref, = re.findall(r' U (\w+'+name+r'E\w+)', names[VERIFY])
            require(' T '+ref+'\n' in names[GR], 'verifier/HIP symbol mismatch')
        fat = work/'unit.fat'
        co = work/(label+'.co')
        tool('llvm-objcopy','--dump-section','.hip_fatbin='+str(fat),work/'fused_gr.o',os.devnull)
        tool('clang-offload-bundler','--type=o','--unbundle','--targets='+q.h.TARGET,
             '--input='+str(fat),'--output='+str(co))
        fat.unlink()
        require('AMDGCN_GFX906' in tool('llvm-readobj','-h',co) and not tool('llvm-nm','-u',co).strip(),
                'unresolved or wrong GPU image')
        records = fetch_records(tool,co)
        for t in range(int(not enabled),4):
            marker = f'gr_read_one_kernelILi{t}E'
            require(marker in names[GR] and sum(marker in k for k in records) == 1, 'missing one-launch kernel')
        print('PASS ', label, 'verifier + full HIP object, linked kernels', len(records), flush=True)
        return units, records, co

    base, a, ca = objects('base')
    apply()
    off, ignored, co = objects('off')
    require(base == off and a == ignored and ca.read_bytes() == co.read_bytes(), 'compiled-out drift')
    on, b, cb = objects('trial')
    apply(True)
    require(all(base[p] != on[p] for p in base) and a.keys() < b.keys(), 'missing trial')
    extra, = b.keys()-a.keys()
    require('gr_read_one_kernelILi0E' in extra, 'wrong new kernel')
    relocated = []
    for name, old in a.items():
        new = b[name]
        if old == new:
            continue
        require(('gr_down_split_kernel' in name or 'gr_down_finish_kernel' in name) and
                old | {'sha256':new['sha256']} == new and
                normalized_split(tool,ca,name) == normalized_split(tool,cb,name), 'unexpected code drift '+name)
        relocated.append(name)
    print('PASS  byte-identical disabled objects,', len(a)-len(relocated), 'unchanged kernels,',
          len(relocated), 'rechecked PC-relative offsets to g_gr_part')
    original, = [name for name in a if 'gr_read_one_kernelILi1E' in name]
    for key, label, sm in ((original,'TG=1',10240), (extra,'odd',16384)):
        data = b[key]
        require(data['kernarg_segment_size'] == a[original]['kernarg_segment_size'] and
                data['group_segment_fixed_size'] == a[original]['group_segment_fixed_size'] and
                data['private_segment_fixed_size'] == data['sgpr_spill_count'] == data['vgpr_spill_count'] == 0,
                'kernel ABI, fixed LDS or spills')
        print(label, 'dynamic LDS', sm, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--strata', type=Path, required=True)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', type=Path)
    args = parser.parse_args()
    require(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp/'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        old, new, apply = restore(args.strata.resolve(), work, env)
        print('PASS  pinned 0067, three-file overlay, unchanged argument layouts and exact reversal', flush=True)
        extract(work, old, new)
        simulate(work, args.sanitize)
        if args.inputs:
            build(tmp, work, env, cc, args.inputs.resolve(), apply)


if __name__ == '__main__':
    main()
