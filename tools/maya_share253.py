#!/usr/bin/env python3
"""Check shared Q8 inputs across real rank-131 CPU jobs with synthetic matrices."""
import argparse
import os
from pathlib import Path
import platform
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import lane_files, public_tree, require, slice_code
from maya_hip_build import build_env
from maya_iq1_single import TOOLS, prepare
from maya_planes233 import pair_source, startup_source
from maya_prepare import TRIALS, inventory, overlay, patch

TRIAL = TRIALS['share253']


def modified(text, old, new):
    require(text.count(old)==1,'host fixture hook changed')
    return text.replace(old,new)


def prepare_lane(root,maya,env,run,tsan,*,full=False):
    prepare(maya.resolve(),root,run)
    path,folder = public_tree(root,maya.resolve(),env,full)
    lane_files(root,path.read_bytes(),folder,tsan)
    patch(root,'maya-rounds142.patch')
    original = inventory(root/'maya')
    overlay(root,TRIAL)
    source = path.read_text()
    cpu = (folder/'ds4_iq_cpu.cpp').read_text()
    h = (folder/'ds4_gguf_cpu.hpp').read_text()
    text = (root/'maya_iq1_single.cpp').read_text()
    startup_source(source,cpu,root)
    pair_source(source,cpu,h,text,root,shared=True)
    (root/'support.inc').write_text(text[:text.index('void check(const Case& c) {')]+'}\n')
    body = slice_code(source,'    void cpu_experts_iq(', '    // ... a layer of both (MXFP4')
    require(body.count('gg::prepare253(')==5,'wrong Q8 producer sites')
    (root/'call.inc').write_text(body)
    # Count actual permutations in the temporary host fixture only.
    reader = modified((folder/TRIAL.include).read_text(),'namespace pair248 {',
                      'namespace pair248 {\ninline std::atomic<int> reordered{0};')
    reader = modified(reader,'setup(const block_q8_K& y, Input& z) {',
                      'setup(const block_q8_K& y, Input& z) {\n    ++reordered;')
    (root/TRIAL.include).write_text(reader)
    overlay(root,TRIAL,reverse=True)
    require(inventory(root/'maya')==original,'incomplete reversal')

    # Share the dispatch and pool fixtures. Drop the mock projection functions.
    paired = (TOOLS/'maya_planes233.cpp').read_text().split('struct Ent {',1)[0]
    (root/'paired.inc').write_text(modified(paired,'unsigned originals=0;',
                                           'std::atomic<unsigned> originals{0};'))
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Original : Host {',1)[0]
    host = modified(host,'#include "ds4_gguf_cpu.hpp"','')
    host = modified(host,'namespace gguf {','namespace gguf {\nusing namespace ::gg;\nconstexpr int kMxCpuMaxN=8;')
    host = modified(host,'struct Layer {','struct Layer {\n    bool mtp=false;')
    host = modified(host,'n_mtp = 3;', 'n_mtp = 3, n_exp = 384;')
    host = modified(host,slice_code(host,'void iq_cpu_gate_up(', '#endif'),'')
    (root/'host.inc').write_text(host)
    isolate_emulation(root)


def isolate_emulation(root):
    # The single-thread oracle records vector lanes. Avoid shared or unbounded
    # diagnostic state here, without changing any simulated intrinsic result.
    emu = root/'maya_iq1_single_emu.hpp'
    text = modified(emu.read_text(),'inline size_t widenings;', 'inline thread_local size_t widenings;')
    text = modified(text,'inline int min_pair, max_pair;', 'inline thread_local int min_pair, max_pair;')
    text = modified(text,'lanes.push_back(as<int32_t>(a));','const auto values=as<int32_t>(a);')
    emu.write_text(modified(text,'lanes.back()[i]','values[i]'))


def exercise(root,exe,env,timeout):
    for flow,tickets,parallel,mode in ((1,0,0,1),(1,1,0,3),(0,0,1,3),(1,0,1,1)):
        settings = dict(DS4_CPU_FLOW=str(flow),DS4_LANE_XQ=str(tickets),DS4_LANE_PAR_QUANT=str(parallel))
        paths = []
        reports = []
        for arm,tag in (('control','stage251'),('trial','share253')):
            out = root/arm
            with out.open('xb') as data:
                check = sp.run([exe,str(mode),arm],cwd=root,stdout=data,stderr=sp.PIPE,timeout=timeout,
                               env={**env,**TRIAL.settings(arm),**settings})
            if exe.name=='native' and check.returncode==77 and not paths:
                print('SKIP  native host lacks AVX2, F16C or FMA')
                out.unlink()
                return
            log = check.stderr.decode(errors='replace')
            require(check.returncode==0,'shared input check failed\n'+log[-2400:])
            lines = log.splitlines()
            require(lines[:3]==[f'ds4: {tag} ready',f'ds4: {tag} selected n=5120 fma={mode}',
                                f'ds4: {tag} selected n=2304 fma={mode}'] and len(lines)==4,
                    'wrong selection\n'+log[-500:])
            paths.append(out)
            reports.append(lines[-1])
        require(reports==['16 cases, 40320 permutations','16 cases, 464 permutations'],
                'unexpected activation work')
        require(paths[0].stat().st_size==20295808 and paths[0].read_bytes()==paths[1].read_bytes(),
                'CPU buffers differ')
        print('PASS ',exe.name,'share253',f'flow={flow} xq={tickets} parallel={parallel} fma={mode}',
              *reports,paths[0].stat().st_size,'bytes identical',flush=True)
        for out in paths:
            out.unlink()


def fixture(args):
    with tempfile.TemporaryDirectory(prefix='maya-share-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        def run(cmd):
            return sp.run(cmd,cwd=root,env=env,stdout=sp.PIPE,check=True,timeout=180)
        prepare_lane(root,args.maya,env,run,args.tsan)
        src = TOOLS/'maya_share253.cpp'
        flags = ['-std=c++20','-O2','-UNDEBUG','-fno-fast-math','-ffp-contract=off',
                 '-pthread','-I',root,*TRIAL.flags('trial','CXX')]
        for compiler in args.cross:
            run([*shlex.split(compiler),*flags,'-c',src,'-o','target.o'])
            print('PASS  x86-64 compile only',compiler)
        if args.sanitize or args.tsan:
            flags += ['-fsanitize='+('thread' if args.tsan else 'address,undefined'),
                      '-fno-sanitize-recover=all','-fno-omit-frame-pointer']
        for native in (False,True):
            if native and platform.machine().lower() not in ('x86_64','amd64'):
                continue
            exe = root/('native' if native else 'emulated')
            run([*shlex.split(os.environ.get('CXX','c++')),*flags,
                 *([] if native else ['-DMAYA_EMULATE']),src,'-o',exe])
            exercise(root,exe,env,480 if args.tsan or args.sanitize else 120)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--cross',action='append',default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sanitize',action='store_true')
    group.add_argument('--tsan',action='store_true')
    fixture(parser.parse_args())
