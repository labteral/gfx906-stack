#!/usr/bin/env python3
"""Check the Qwen4 single-row route/plan patch on local pinned 0067 sources."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import maya_hip_build as hip
import qwen4_head as head
import qwen4_hip_build as h
import qwen4_staged154 as staged
from qwen4_offline import CUDA, require, run

PATCH = Path(__file__).with_suffix('.patch')
SOURCE = PATCH.with_suffix('.cpp')
LAYER = head.CORE/'layer.cpp'
ROUTER = CUDA/'router_top10.cu'
PLAN = staged.PLAN
EXTRA = {LAYER: '424ebd3e0104e82336285e5cbaf56e8e1376082f',
         ROUTER: '7f98354218f4dce0d01bf2e4f862d9d22da5c4b7',
         PLAN: staged.EXTRA[PLAN]}
TRIAL = '4253c0c7697777da8fc9af16180eb8e8a7350c07'
SWITCH = 'STRATA_GFX906_SINGLE189'
DEFINE = '-DSTRATA_TEST_SINGLE189=1'


def restore(src, work, env):
    with scoped.dict(head.BLOBS, EXTRA):
        head.restore(src, work, env)
    data = PATCH.read_bytes()
    stats = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='patch scope')
    require(stats == b'25\t0\tengine/src/core/layer.cpp\n', 'expected one host addition')

    def apply(reverse=False):
        run(work, ['git','apply','--no-index','--whitespace=error', *(['-R'] if reverse else []), '-'],
            data=data, stage='reverse' if reverse else 'apply')
        require(h.blob(work/LAYER) == (EXTRA[LAYER] if reverse else TRIAL), 'wrong layer digest')

    before = (work/LAYER).read_bytes()
    apply()
    after = (work/LAYER).read_text()
    apply(True)
    require(before == (work/LAYER).read_bytes(), 'inexact reversal')
    caller = (work/head.VERIFY).read_text()
    require('const bool want_plan = ar_on() && !rs_on_ && rpa.res_layer != nullptr && rpa.counter != nullptr;' in caller
            and 'want_plan ? &rpa : nullptr' in caller and 'plan_fused_g906 = plan_done;' in caller
            and 'if (!plan_fused_g906)\n            resident_plan(' in caller, 'caller drift')
    return before.decode(), after, apply


def function(text, start):
    i = text.index(start)
    return text[i:re.compile(r'^}(?=;|$)', re.M).search(text, i).end()]


def device(source):
    text = re.sub(r'__global__ void (?:__launch_bounds__\(\w+\) )?', 'Lane ', source)
    text = text.replace('extern __shared__ unsigned char s_raw[];', 'alignas(16) static unsigned char s_raw[4096];')
    text = text.replace('__shared__ ', 'static ').replace('return;', 'co_return;')
    require(text.count('Lane ') == 1 and '__syncthreads()' in text, 'unexpected kernel')
    return text


def extract(work, before, after):
    def save(name, text):
        (work/(name+'.inc')).write_text(text+'\n')
    src = (work/ROUTER).read_text()
    control = (work/PLAN).read_text()
    require('constexpr int RT_MAX_THREADS = 512;' in src and 'constexpr int RTP_NT = 256;' in src and
            'constexpr int kResidentPlanNarrow = 128;' in control and
            'resident_plan_kernel<kResidentPlanNarrow, false><<<' in control, 'block size drift')
    save('fast', device(function(src, 'template <bool FORCE_SERIAL>')))
    save('plan', device(function(src, '__global__ void __launch_bounds__(RTP_NT) router_top10_plan_kernel(')))
    save('resident', device(function(control, 'template <int NT, bool AllowPartial = false>\n__global__ void __launch_bounds__(NT) resident_plan_kernel(')))
    gate = function(src, 'bool router_top10_plan_gfx906(')
    save('gate', gate[:gate.index('    const size_t taken_bytes')]+'    return true;\n#endif\n}')
    hdr = (work/h.INCLUDE/'core/layer.hpp').read_text()
    save('args', function(hdr, 'struct RoutePlanArgs {')+';')
    for label, source in [('baseline',before),('trial',after)]:
        save(label, function(source, 'bool moe_route_window_g906('))


def simulate(work, sanitize):
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    cxx = os.environ.get('CXX', 'clang++')
    sp.run([cxx,'-std=c++20','-O2','-ffp-contract=off','-I.',*flags,SOURCE,'-o','check'], cwd=work, check=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('STRATA_')}
    for flag in (None, '', '0', '10', '1'):
        for extra in (None, 'STRATA_GFX906_ROUTE_PLAN', 'STRATA_HIP_ROUTER_FAST',
                      'STRATA_ROUTE_PER_TOKEN', 'STRATA_ROUTE_PROJ_PER_TOKEN'):
            opts = dict(env)
            if flag is not None:
                opts[SWITCH] = flag
            if extra:
                opts[extra] = '0'
            sp.run(['./check', 'active' if flag == '1' and not extra else 'fallback'],
                   cwd=work, env=opts, check=True)
    print('PASS  activation and fallback checks in 25 independent processes', flush=True)
    sp.run(['./check', 'math'], cwd=work, env=env, check=True)


def builds(tmp, work, env, cc, inputs, apply):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    version = tool(cc.name, '--version').splitlines()[0]
    require('clang version 23.1.8' in version, 'expected LLVM 23.1.8')
    root = hip.headers(tmp, inputs, env)
    device, host = head.flags(root)
    common = ['-Wno-unused-value', '-Wno-deprecated-declarations']

    def compile_obj(src, options):
        obj = work/'unit.o'
        sp.run([cc, *options, *common, '-c', src, '-o', obj], env=env, cwd=work, check=True)
        require('elf64-x86-64' in tool('llvm-readobj', '-h', obj), 'Linux host')
        return obj.read_bytes(), tool('llvm-nm', obj)

    def image():
        _, names = compile_obj(ROUTER, device)
        tool('llvm-objcopy', '--dump-section', '.hip_fatbin=router.fat', 'unit.o', os.devnull)
        tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets='+h.TARGET,
             '--input=router.fat', '--output=router.co')
        require('AMDGCN_GFX906' in tool('llvm-readobj', '-h', 'router.co') and
                not tool('llvm-nm', '-u', 'router.co').strip(), 'unresolved or wrong GPU image')
        bodies = tool('llvm-nm','router.co')
        for marker in ('router_top10_fast_kernelILb0EE', 'router_top10_plan_kernel'):
            require(marker in names and marker in bodies, 'missing host or device entry')
        code = (work/'router.co').read_bytes()
        (work/'router.co').unlink()
        (work/'router.fat').unlink()
        return names, code

    _, caller = compile_obj(head.VERIFY, host)
    (route,) = re.findall(r' U (\w+moe_route_window_g906E\w+)', caller)
    original, base = compile_obj(LAYER, host)
    (plan,) = re.findall(r' U (\w+router_top10_plan_gfx906E\w+)', base)
    api, code = image()
    apply()
    off, _ = compile_obj(LAYER, host)
    trial, names = compile_obj(LAYER, [*host, DEFINE])
    api2, code2 = image()
    apply(True)
    require(original == off and original != trial, 'compiled-out layer drift')
    require(all((SWITCH.encode()+b'\0' in obj) == enabled for obj,enabled in
                ((original, False), (off, False), (trial, True))), 'activation marker')
    require(all(' T '+route+'\n' in n and ' U '+plan+'\n' in n for n in (base,names)) and
            all(' T '+plan+'\n' in n for n in (api,api2)), 'ABI mismatch')
    require(code == code2, 'changed device binary')
    print('PASS  Linux verifier, layer, HIP router and ABI, exact compiled-out layer')
    print('PASS  identical gfx906 router ELF, bytes', len(code), 'SHA256', hashlib.sha256(code).hexdigest())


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
        env = staged.environment(tmp, cc)
        before, after, apply = restore(args.strata.resolve(), work, env)
        print('PASS  Strata 0067 host-only overlay and byte-exact reversal', flush=True)
        extract(work, before, after)
        simulate(work, args.sanitize)
        if args.inputs:
            builds(tmp, work, env, cc, args.inputs.resolve(), apply)


if __name__ == '__main__':
    main()
