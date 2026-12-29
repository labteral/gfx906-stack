#!/usr/bin/env python3
"""Check all-resident Qwen4 handling of invalid router rows in the pinned 0067 code."""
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
from qwen4_offline import require, run

PATCH = Path(__file__).with_suffix('.patch')
API = q.h.INCLUDE / 'kernels/verify_kernels.hpp'
VERIFY = q.head.VERIFY
FLAG = 'STRATA_TEST_FINITE196'
Q4 = q.h.INCLUDE/'core/q4_opt.hpp'
LAYER_API = q.h.INCLUDE/'core/layer.hpp'
ROUTER_API = q.h.INCLUDE/'kernels/router_top10.hpp'
BASE = {API:'9afef07baff5286a04952fddfe7f9d3285a3d8d2', VERIFY:q.head.BLOBS[VERIFY],
        Q4:'8a8b81275070b54cd0f7961d20f4d78a78179187', LAYER_API:'d84e088e94bed94def4897bda584ca3a776a46b9',
        ROUTER_API:'15239174d8176f7e819ad02e363e7b0c00f66a0b', **q.EXTRA}
TRIAL = {API:'3c9082c25baa51a291396b617996c895478377f0', VERIFY:'0c25bb65efe84e6b4aa8dbd1f1c16130d374d252',
         q.ROUTER:'6bc9b09bd0d71fda1a95f2307c19a28b425933a3', q.PLAN:'020e901dd45d4a97fd7a0ac6f02bc2dd2e1b85e8',
         Q4:'aae2d262a312cf4cd2e341bbb9976086c5460563', LAYER_API:'93ad913dd0d55f191caae6ca7307c2b816c768d5',
         ROUTER_API:'b2f5c43ba9169734001a2de5980cd7a6854c8cfa', q.LAYER:'845fe932111979b3ee47ee5a1f8f20e9498ff358'}


def restore(src, work, env):
    with scoped.dict(q.head.BLOBS, BASE):
        q.head.restore(src, work, env)
    data = PATCH.read_bytes()
    stats = run(work, ['git','apply','--no-index','--numstat','-'], data=data, stage='scope')
    require(sorted(Path(line.split()[2]) for line in stats.decode().splitlines()) == sorted(BASE), 'scope')

    def apply(reverse=False):
        run(work, ['git','apply','--no-index','--whitespace=error-all', *(['-R'] if reverse else []), '-'],
            data=data, stage='reverse' if reverse else 'apply')
        require({f:q.h.blob(work/f) for f in BASE} == (BASE if reverse else TRIAL), 'wrong tree')

    old = {f:(work/f).read_text() for f in BASE}
    apply()
    new = {f:(work/f).read_text() for f in BASE}
    apply(True)
    require(old == {f:(work/f).read_text() for f in BASE}, 'reversal')
    return old, new, apply


def extract(work, old, new):
    for name, sources in [('before',old),('after',new)]:
        router, plan = sources[q.ROUTER], sources[q.PLAN]
        selectors = [
            '__global__ void router_top10_kernel(',
            '__global__ void __launch_bounds__(64) router_top10_wave_kernel(',
            'template <bool FORCE_SERIAL>',
            '__global__ void __launch_bounds__(RTP_NT) router_top10_plan_kernel(']
        bodies = [q.device(q.function(router, tag)) for tag in selectors]
        bodies.append(q.device(q.function(plan, 'template <int NT, bool AllowPartial = false>\n'
                                          '__global__ void __launch_bounds__(NT) resident_plan_kernel(')))
        bodies.append(q.device(q.function(plan, 'template <int NT>\n__global__ void '
                                          '__launch_bounds__(NT) route_tail_renorm_kernel(')))
        (work/(name+'.inc')).write_text('\n'.join(bodies)+'\n')
    gate = q.function(new[q.ROUTER], 'bool router_top10_plan_gfx906(')
    host = q.function(new[q.PLAN], 'bool resident_plan196(')
    host, n = re.subn(r'<<<[^\n]+?>>>', '', host)
    require(n == 2, 'narrow and wide launch')
    parts = [gate[:gate.index('    const size_t taken_bytes')]+'    return true;\n#endif\n}',host]
    verify = new[VERIFY]
    require('if (!resident_plan196(parts_ + (size_t) tb * K * N,' in verify and
            'rpa.parts196 = parts_ + (size_t) tb * K * N;' in verify and 'if (!plan_fused_g906)' in verify and
            'rp->parts196, (int) g.n_embd' in new[q.LAYER], 'host dispatch')
    require(verify.count('!plan196_ok(h_plan_err_, released_, err)') == 5, 'status checks')
    for tag in ('stage_batch','pl_launch'):
        fn = q.function(verify,'bool Verifier::'+tag+'(')
        require(fn.index('released_.load()') < fn.index('*(volatile uint32_t*) h_plan_err_ = 0;'), 'reset order')
    for tag, terminal in (('bool Verifier::run_slot_rows(', 'if (!sample_rows(S, err))'),
                          ('int Verifier::batch_poll(', 'if (!sample_rows(S, err))'),
                          ('bool Verifier::pl_finish(', 'if (le_ < g.n_layers) return true;')):
        fn = q.function(verify,tag)
        require(fn.index('!plan196_ok(') < fn.index(terminal), 'output before status')
    parts.extend([q.function(verify,'static bool plan196_ok('), q.function(verify,'bool batch_self_commit_on()')])
    router = new[Q4]
    test, = re.findall(r'inline bool q4_router_fast\(long long, long long\) \{ return false; \}',router)
    parts.append(test)
    (work/'dispatch.inc').write_text('\n'.join(parts)+'\n')


def simulate(work, sanitize):
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    cxx = os.environ.get('CXX', 'clang++')
    sp.run([cxx,'-std=c++20','-O2','-ffp-contract=off','-fno-strict-aliasing','-I.',*flags,
            PATCH.with_suffix('.cpp'),'-o','check'], cwd=work, check=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('STRATA_')}
    sp.run([work/'check'], cwd=work, env=env, check=True)


def build(tmp, work, env, cc, inputs, apply):
    from maya_ack177 import fetch_records

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    require('clang version 23.1.8' in tool(cc.name,'--version'), 'expected LLVM 23.1.8')
    device, host = q.head.flags(q.hip.headers(tmp,inputs,env))

    def objects(enabled):
        flags = ['-D'+FLAG+'=1'] if enabled else []
        units, symbols, kernels = {}, {}, {}
        for src in (VERIFY, q.LAYER, q.ROUTER, q.PLAN):
            gpu = src in (q.ROUTER, q.PLAN)
            opts = [*device, '-cuid=qwen4_finite196'] if gpu else host
            obj = work/(src.stem+'.o')
            sp.run([cc,*opts,*flags,'-Wno-deprecated-declarations','-Wno-unused-value','-c',src,'-o',obj],
                   check=True, env=env, cwd=work)
            require('elf64-x86-64' in tool('llvm-readobj','-h',obj), 'Linux host')
            units[src] = obj.read_bytes()
            symbols[src] = tool('llvm-nm',obj)
            if not gpu:
                continue
            co = work/'unit.co'
            tool('llvm-objcopy','--dump-section','.hip_fatbin=unit.fat',obj,os.devnull)
            tool('clang-offload-bundler','--type=o','--unbundle','--targets='+q.h.TARGET,
                 '--input=unit.fat','--output=unit.co')
            require('AMDGCN_GFX906' in tool('llvm-readobj','-h',co) and
                    not tool('llvm-nm','-u',co).strip(), 'incorrect device link')
            kernels[src] = fetch_records(tool,co)
            co.unlink()
            (work/'unit.fat').unlink()
        require(('resident_plan196' in symbols[VERIFY]) == enabled and
                (b'invalid Qwen4 router weights' in units[VERIFY]) == enabled, 'host check activation')
        for name in ('resident_planE','resident_plan196E') if enabled else ('resident_planE',):
            ref, = re.findall(r' U (\w+'+name+r'\w+)',symbols[VERIFY])
            require(' T '+ref+'\n' in symbols[q.PLAN], 'resident plan ABI')
        ref, = re.findall(r' U (\w+router_top10_plan_gfx906E\w+)',symbols[q.LAYER])
        require(' T '+ref+'\n' in symbols[q.ROUTER], 'fused plan ABI')
        return units, kernels

    base, a = objects(False)
    apply()
    off, ignored = objects(False)
    on, b = objects(True)
    apply(True)
    require(a == ignored and base == off, 'disabled overlay changed objects')
    require(all(base[k] != on[k] for k in base), 'unmodified unit')
    require(len(a[q.ROUTER]) == len(b[q.ROUTER]) == 5, 'router scope')
    for key, before in a[q.ROUTER].items():
        fused = 'router_top10_plan_kernel' in key
        if fused:
            other, = [name for name in b[q.ROUTER] if 'router_top10_plan_kernel' in name]
            after = b[q.ROUTER][other]
        else:
            after = b[q.ROUTER][key]
        require(before['sha256'] != after['sha256'] and
                ((after['kernarg_segment_size'] > before['kernarg_segment_size']) if fused else
                 after['kernarg_segment_size'] == before['kernarg_segment_size']) and
                before['group_segment_fixed_size'] == after['group_segment_fixed_size'],
                'unexpected activation or workspace drift')
        require(after['vgpr_spill_count'] == after['sgpr_spill_count'] == after['private_segment_fixed_size'] == 0,
                'router scratch')
    other = lambda table: {k for k in table if 'resident_plan_kernel' not in k}
    resident = [k for k in b[q.PLAN] if 'resident_plan_kernel' in k]
    require(other(a[q.PLAN]) == other(b[q.PLAN]) and len(a[q.PLAN]) == len(b[q.PLAN]) and
            len(resident) == 4, 'resident plan inventory')
    print('PASS  four identical compiled-out objects, both host plan symbols, five changed selectors,',
          len(b[q.PLAN]), 'verification kernels including four resident entries')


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
        old, new, apply = restore(args.strata.resolve(), work, env)
        print('PASS  pinned 0067 tree, eight-file overlay and exact reversal', flush=True)
        extract(work, old, new)
        simulate(work, args.sanitize)
        if args.inputs:
            build(tmp, work, env, cc, args.inputs.resolve(), apply)


if __name__ == '__main__':
    main()
