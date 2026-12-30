#!/usr/bin/env python3
"""Replay Strata's host scratch selection and check the narrow and wide HIP objects."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from qwen4_fc210 import between, check, fn, q

HERE = Path(__file__).resolve().parent
PATCH = HERE/'qwen4-pools234.patch'
HEADER = q.CUDA/'gfx906_pools234.cuh'
N, W = q.head.NARROW, q.head.WIDE
SWITCH = 'STRATA_TEST_POOLS234'
OUTPUTS = {N: '03f487e9b280fcdb3bbf45f3d732895bb2e26d19', W: 'd29592922db63bd7f71f0026c30d9c6aaae1842d',
           HEADER: 'e9a0ebee71a745b4be8071ba2e9a5abf481ee9bb'}


def stage(work, env, src):
    q.head.restore(src, work, env)
    data = PATCH.read_bytes()
    def apply(*args):
        return sp.check_output(['git','apply','--no-index','--whitespace=error-all',*args,'-'],
                               input=data,env=env,cwd=work)
    changed = [Path(s.split('\t')[-1]) for s in apply('--numstat').decode().splitlines()]
    check(changed==sorted(OUTPUTS) and not (work/HEADER).exists(), 'unexpected patch scope')
    base = {p:(work/p).read_bytes() for p in (N,W)}
    apply('--check')
    apply()
    check(all(q.h.blob(work/p)==oid for p,oid in OUTPUTS.items()),'incorrect patched files')
    apply('-R')
    check(not (work/HEADER).exists() and all((work/p).read_bytes()==base[p] for p in base),'failed reversal')
    apply()
    print('PASS  pinned 0067 sources and exact reversal',flush=True)
    return apply


def extract(work):
    narrow,wide = [(work/p).read_text() for p in (N,W)]
    # Keep both the original and trial host code. Replace only the actual launch expressions.
    pieces = [
        between(narrow,'bool on(const char*','void check_launch'),
        between(narrow,'constexpr int kSets =','template <class D, int TP'),
        fn(narrow,'void gfx906_narrow_init()'),
        fn(narrow,'bool gfx906_narrow_hc_read('),
        fn(wide,'inline int env_min_t('),
        between(wide,'constexpr int HN =','__device__ __forceinline__ float sig('),
        between(wide,'#if STRATA_TEST_POOLS234 == 1\npools234::Pool','void check_launch'),
        fn(wide,'bool gfx906_wide_router('),
        fn(wide,'void gfx906_wide_init()'),
        fn(wide,'bool gfx906_wide_hc_read('),
    ]
    text,count = re.subn(r'<<<[^\n]*?>>>','', '\n'.join(pieces))
    check(count==12 and '<<<' not in text,'launch sites changed')
    (work/'dispatch.inc').write_text(text+'\n')


def replay(work, sanitize, thread):
    extract(work)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('STRATA_','GIT_'))}
    flags = ['-std=c++17','-pthread','-I.', '-I'+str(q.CUDA)]
    if thread:
        flags += ['-O1','-fsanitize=thread','-fno-omit-frame-pointer']
        env['TSAN_OPTIONS'] = 'halt_on_error=1'
    elif sanitize:
        flags += ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    else:
        flags += ['-O2']
    for active,limit in ((0,64),(1,64),(1,12)):
        out = work/'replay'
        sp.run([env.get('CXX','c++'),*flags,f'-D{SWITCH}={active}',f'-DMAX_ROWS={limit}',
                HERE/'qwen4_pools234.cpp','-o',out],check=True,cwd=work,env=env,timeout=180)
        result = sp.run([out],env=env,cwd=work,text=True,capture_output=True,timeout=45)
        check(result.returncode==0,'scratch replay failed\n'+result.stderr[-1100:])
        if active:
            for failure in ('storage','setup stream'):
                check(result.stderr.count('gfx906 pools234: '+failure+' cleanup failed')==1,
                      'silent or repeated cleanup failure')
        disabled = dict(env,STRATA_GFX906_NARROW_HC='0',STRATA_GFX906_WIDE_HC='0')
        sp.run([out,'disabled'],env=disabled,cwd=work,timeout=45,check=True)
        print('PASS ',result.stdout.strip(),flush=True)


def build(tmp,work,env,cc,inputs,apply):
    from maya_ack177 import fetch_records
    def tool(name,*args):
        return sp.check_output([cc.with_name(name),*args],cwd=work,env=env,text=True)
    check('clang version 23.1.8' in tool(cc.name,'--version') and
          'LLD 23.1.8' in sp.check_output(['ld.lld','--version'],env=env,text=True),'LLVM version')
    flags,_ = q.head.flags(q.hip.headers(tmp,inputs,env))
    flags += ['-Wno-pass-failed','-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    for arm in ('trial','control','off'):
        if arm=='control':
            apply('-R')
        if arm=='off':
            apply()
        for src,count in ((N,33),(W,19)):
            tag = src.stem
            obj = tmp/(arm+'-'+tag+'.o')
            defines = ['-D'+SWITCH+'=1'] if arm=='trial' else []
            sp.run([cc,*flags,*defines,'-cuid=pools234_'+tag,'-c',src,'-o',obj],check=True,cwd=work,env=env)
            if arm=='off':
                check(obj.read_bytes()==(tmp/('control-'+tag+'.o')).read_bytes(),'disabled host object differs')
                print('PASS  compiled out',tag,'byte exact',flush=True)
                continue
            imports = tool('llvm-nm','-u',obj)
            for name in ('hipStreamGetDevice','hipStreamGetId','hipGetDevice'):
                check((name in imports)==(arm=='trial'),'unexpected import '+name)
            for name in ('hipStreamCreateWithFlags','hipMemsetAsync','hipStreamSynchronize',
                         'hipStreamDestroy','hipFree'):
                check((name in imports)==(arm=='trial' and src==N),'unexpected import '+name)
            fat,co = tmp/'unit.fat',obj.with_suffix('.co')
            tool('llvm-objcopy','--dump-section','.hip_fatbin='+str(fat),obj,os.devnull)
            tool('clang-offload-bundler','--type=o','--unbundle','--targets='+q.h.TARGET,
                 '--input='+str(fat),'--output='+str(co))
            fat.unlink()
            check('AMDGCN_GFX906' in tool('llvm-readobj','-h',co) and not tool('llvm-nm','-u',co).strip(),
                  'wrong GPU target or unresolved device symbols')
            check(len(fetch_records(tool,co))==count,'unexpected kernel count')
            image = co.read_bytes()
            if arm=='control':
                check(image==(tmp/('trial-'+tag+'.co')).read_bytes(),'device image changed')
            print('PASS ',arm,tag,count,len(image),hashlib.sha256(image).hexdigest(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--strata',required=True,type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--clang',type=Path)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--sanitize',action='store_true')
    methods.add_argument('--thread-sanitize',action='store_true')
    args = parser.parse_args()
    check(bool(args.inputs)==bool(args.clang),'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp/'tree'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp,cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        apply = stage(work,env,args.strata.resolve())
        replay(work,args.sanitize,args.thread_sanitize)
        if args.inputs:
            build(tmp,work,env,cc,args.inputs.resolve(),apply)


if __name__=='__main__':
    main()
