#!/usr/bin/env python3
"""Exercise the local and shared AVX2 readers with Maya's linked CPU kernels and ggml."""
import argparse
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_index260 as index
from maya_cpu_offline import LLAMA, TOOLS, require, slice_code, unpack
from maya_hip_build import build_env
from maya_prepare import inventory, overlay
from maya_share253 import TRIAL, modified, prepare_lane

SCHEDULES = (('serial',1,0,0), ('tickets',1,1,0), ('parallel',0,0,1), ('split',1,0,1))
ARMS = ('stock','stage251','share253')
INDEX_ARMS = (*ARMS,*index.DIRECT)
INPUTS = 276
SLOTS = 516
TOTAL = INPUTS*20*292 + SLOTS*(9*292+4*(2304+5120))


def prepare(root,maya,llama,env):
    def run(cmd):
        return sp.run(cmd,cwd=root,env=env,stdout=sp.PIPE,check=True,timeout=180)
    prepare_lane(root,maya,env,run,False,full=True)
    unpack(llama,LLAMA,root/'llama',env,'ggml','cmake')
    base = inventory(root/'maya')
    overlay(root,TRIAL)
    folder = root/'maya/src/ds4'
    # Native x86 uses the exact patched translation unit and header, without counters.
    shutil.copyfile(folder/'ds4_gguf_cpu.hpp',root/'ds4_gguf_cpu.hpp')
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Original : Host {',1)[0]
    host = modified(host,'struct Layer {','struct Layer {\n    bool mtp=false;')
    host = modified(host,'n_mtp = 3;', 'n_mtp = 3, n_exp = 384;')
    (root/'host254.inc').write_text(host)
    data = (TOOLS/'maya_cpu_native.cpp').read_text()
    (root/'weights254.inc').write_text(slice_code(data,'struct Native {','    void test(')+'};\n')
    reader = slice_code((TOOLS/'maya_share253.cpp').read_text(),'struct Reader : Host {','void guards()')
    (root/'reader254.inc').write_text(reader)
    # Share the real descriptor with the emulated reader on non-x86 builds.
    decl = root/'decl.inc'
    text = decl.read_text()
    decl.write_text('using ::maya::ds4::gguf::IqCpu;\n'+text[text.index('struct alignas(32) Input253'):])
    shutil.copyfile(TOOLS/'maya_cpu_native.cmake',root/'CMakeLists.txt')
    shutil.copyfile(TOOLS/'maya_lane254.cpp',root/'maya_lane254.cpp')
    return base


def build(root,env,jobs,*,calls=False):
    for cmd in (['cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release',
                 '-DCALLS256=' + ('ON' if calls else 'OFF'),
                 '-DFETCHCONTENT_FULLY_DISCONNECTED=ON','-DLANE254=ON'],
                ['cmake','--build','build','--target','lane254','-j',str(jobs)]):
        sp.run(cmd,cwd=root,env=env,check=True,stdout=sys.stderr,timeout=600)
    return root/'build/lane254'


def settings(arm,schedule,*,indices=False):
    _,flow,tickets,parallel = schedule
    require(arm in (INDEX_ARMS if indices else ARMS),'unsupported reader')
    path = index.DIRECT.get(arm,arm)
    env = TRIAL.settings('trial' if path=='share253' else 'control')
    if indices:
        env[index.FLAG]=str(int(arm in index.DIRECT))
    if arm=='stock':
        env['DS4_TEST_STAGE251']='0'
    return dict(env,DS4_CPU_FLOW=str(flow),DS4_LANE_XQ=str(tickets),DS4_LANE_PAR_QUANT=str(parallel),
                DS4_FAST_IQ2XXS='0')


def markers(lines,arm,*,down=True):
    markers = [line for line in lines if line.startswith(('ds4: stage251','ds4: share253','ds4: pair248'))]
    mode = 0
    if arm!='stock':
        require(len(markers)==2+int(down),'incomplete paired reader')
        match = re.fullmatch(rf'ds4: {arm} selected n=5120 fma=([13])',markers[1])
        require(match and markers[0]==f'ds4: {arm} ready' and
                (not down or markers[2]==f'ds4: {arm} selected n=2304 fma={match[1]}'),'wrong reader or FMA mode')
        mode = int(match[1])
    else:
        require(not markers,'paired reader selected on stock arm')
    return mode


def inspect(lines,arm):
    mode = markers(lines,arm)
    results = [line for line in lines if line.startswith('lane254')]
    expected = rf'lane254 calls=36 slots={SLOTS} inputs={INPUTS} single=72 mixed=258 jobs=(\d+)'
    match = re.fullmatch(expected,results[0]) if len(results)==1 else None
    require(match and int(match[1])>0,'wrong worker coverage')
    return mode,int(match[1])


def exercise(root,exe,env,*,require_native=False,indices=False):
    native = platform.machine().lower() in ('x86_64','amd64')
    require(native or not require_native,'native AVX2 requires x86-64')
    label = 'native AVX2' if native else 'emulated AVX2'
    fma = ref = None
    arms = INDEX_ARMS if indices else ARMS
    for schedule in SCHEDULES:
        _,flow,tickets,_ = schedule
        # Only count work dispatched by run_nodes(). Independently quantized
        # blocks from the auxiliary pool are outside this counter.
        jobs = 36*4*(36+80+flow) + tickets*INPUTS
        for arm in arms:
            path = index.DIRECT.get(arm,arm)
            proc = sp.run([exe,path],cwd=root,env={**env,**settings(arm,schedule,indices=indices)},
                          capture_output=True,timeout=300)
            log = proc.stderr.decode(errors='replace')
            if native and proc.returncode==77 and fma is None and arm=='stage251' and not proc.stdout:
                require(not require_native,'native calibration did not select a fused AVX2 reader')
                print('SKIP  native IQ1_S calibration did not select a fused AVX2 reader')
                return
            require(proc.returncode==0,'linked CPU lane failed\n'+log[-1200:])
            if indices:
                index.verify(log.splitlines(),arm)
            mode,count = inspect(log.splitlines(),path)
            if mode:
                require(fma in (None,mode),'FMA choice changed')
                fma=mode
            require(len(proc.stdout)==TOTAL and jobs==count,'incomplete buffer or changed job count')
            if ref is None:
                ref = proc.stdout
            else:
                require(proc.stdout==ref,'linked projection bytes changed')
        print('PASS  lane254',label,'real ggml Q8_K and IQ2_XXS',schedule[0],f'FMA={fma}',
              jobs,'jobs',TOTAL,'bytes identical across',len(arms),'paths',flush=True)
    return fma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--llama',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--require-native',action='store_true',help='fail on emulation or calibration fallback')
    args = parser.parse_args()
    require(args.jobs>0,'invalid build job count')
    with tempfile.TemporaryDirectory(prefix='maya-linked-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        base = prepare(root,args.maya,args.llama,env)
        exe = build(root,env,args.jobs)
        exercise(root,exe,env,require_native=args.require_native)
        overlay(root,TRIAL,reverse=True)
        require(inventory(root/'maya')==base,'incomplete source reversal')


if __name__=='__main__':
    main()
