#!/usr/bin/env python3
"""Compare IQ2_XXS with Maya's automatic CPU path in a single calibrated process."""
import argparse
import hashlib
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_calls256 as calls
import maya_cpu_offline as cpu
import maya_cap268 as cap
import maya_signs263 as signs
from maya_cpu_offline import TOOLS, require, slice_code
from maya_share253 import modified

ARMS = ('automatic','iq2v263','signs263')
PAIRS = {'iq2v263':(0,1),'signs263':(0,2),'paired-v1':(1,2)}
DOWN = ('native','two-table','one-table','v1','v2','v3','fast')
GATE = ('native',*(f'own-{i}' for i in range(4)),*(f'fast-{i}' for i in range(4)))
WIDTHS = (4096,2304)


def calibration(src):
    # The hint is global in Maya. Change only the two IQ2_XXS streaming
    # comparisons, including both allocation and use of their row buffers.
    src = modified(src,'rb = ggml_row_size(t, tv_n());',
                   'rb = ggml_row_size(t, type == GGML_TYPE_IQ2_XXS ? ::width264 : tv_n());')
    src = modified(src,'const int n = big ? tv_n() : 4096,',
                   'const int n = big ? (type == GGML_TYPE_IQ2_XXS ? ::width264 : tv_n()) : 4096,')
    src = modified(src,'const int n = tv_n(), rows =','const int n = ::width264, rows =')
    # Verify the actual stride before entering either calibration timer.
    code = '    std::vector<uint8_t> w(big ? 0 : rb * rows), a(ab * (size_t) nt);'
    src = modified(src,code,'    if (type == GGML_TYPE_IQ2_XXS && big) {\n'
                   '        assert(big->rb == rb && rb == size_t(::width264 / 256 * 66));\n'
                   '        if (variant == 0 && nt == 1) ++::checks264;\n    }\n'+code)
    fast = '        constexpr int kMaxNt = 6;'
    return modified(src,fast,'        assert(big.rb == rb && rb == size_t(::width264 / 256 * 66));\n'+fast)


def instrument(root,patched):
    # Keep the original down dispatch as control. Retain the checked reader
    # and its 2,304-value self-test, without any production override branch.
    original = (root/'maya'/signs.SOURCE).read_text()
    start,end = 'void iq_cpu_down(const IqCpu& f,','void iq_cpu_row_hint(int n)'
    patched = modified(patched,slice_code(patched,'static int down263() {',end),
                       '#endif\n\n'+slice_code(original,start,end))
    (root/'iq_down264.inc').write_text(calibration(patched))
    data = (TOOLS/'maya_cpu_native.cpp').read_text()
    weights = slice_code(data,'struct Native {','    void test(')+'};\n'
    (root/'weights264.inc').write_text(calls.weights(weights))
    for name in ('maya_auto264.cpp','maya_auto264_probe.cpp','maya_banks.hpp'):
        shutil.copyfile(TOOLS/name,root/name)


def prepare(root,maya,llama,env):
    def run(cmd):
        sp.run(cmd,cwd=root,env=env,check=True,timeout=120)
    source,headers = cpu.public_tree(root,maya,env,True)
    cpu.prepare(root,source,headers,run,False)
    cpu.unpack(llama,cpu.LLAMA,root/'llama',env,'ggml','cmake')
    shutil.copyfile(TOOLS/'maya_cpu_offline.cpp',root/'maya_cpu_offline.cpp')
    shutil.copyfile(TOOLS/'maya_cpu_native.cmake',root/'CMakeLists.txt')
    instrument(root,signs.instrument(root))


def build(root,env,jobs):
    for cmd in (['cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release',
                 '-DFETCHCONTENT_FULLY_DISCONNECTED=ON','-DAUTO264_ONLY=ON'],
                ['cmake','--build','build','--target','iq-auto','-j',str(jobs)]):
        sp.run(cmd,cwd=root,env=env,check=True,stdout=sys.stderr,timeout=600)
    return root/'build/iq-auto'


def verify(case,width,pair,passes,zone,limit,lines,raw,*,require_native,iq1=1,capped=False):
    lines = cap.audit(lines,capped)
    require(not capped or not passes,'cannot time a limited selector')
    require(case.td==16 and width in WIDTHS and pair in PAIRS.values() and iq1 in (0,1),'unsupported IQ2 trial')
    rows = [s for s in lines if s.startswith('auto264')]
    n = 9 if passes else 1
    require(len(rows)==4+3*n and not any(s.startswith('ds4: signs263') for s in lines),
            'incomplete comparison or a forced reader')
    title = (rf'auto264 layout={case.layout} workers={case.workers} banks={case.banks} width={width} '
             rf'iq1rows={iq1} gate=(-?\d+) down=(-?\d+)')
    start = re.fullmatch(title,rows[0])
    require(start,'unexpected CPU setup or calibration width')
    gate,down = map(int,start.groups())
    if capped:
        cap.readers(gate,down)
    native = 0<=gate<len(GATE) and 0<=down<len(DOWN)
    require(native or (gate==down==-1 and not require_native and not passes),
            'AVX2 unavailable, invalid path or failed arithmetic self-check')
    require(len(raw)==case.banks*case.size and
            len({raw[i*case.size:(i+1)*case.size] for i in range(case.banks)})==case.banks,
            'missing or repeated bank')
    for arm in range(3):
        live = case.banks*5120*(2 if case.layout=='mixed' else case.groups) if native and arm else 0
        orig = case.banks*5120*case.groups-live
        require(rows[1+arm]==f'auto264 dry={arm} jobs={case.jobs*case.banks} chosen={live} original={orig}',
                'unexpected job count or IQ2 reader coverage')
    calls_n = passes or case.banks
    data = []
    for i in range(n):
        group = []
        for j,arm in enumerate((*pair,pair[0])):
            pattern = (rf'auto264 bracket={i} arm={arm} calls={calls_n} jobs={case.jobs*calls_n} '
                       r'ns=(\d+) uj=(\d+)')
            sample = re.fullmatch(pattern,rows[4+i*3+j])
            require(sample,'wrong order, worker job or call count')
            ns,uj = map(int,sample.groups())
            require(ns>=10_000_000 if passes else ns==0,'unexpected or short interval')
            require(passes and limit and 0<uj<limit if zone is not None else uj==0,'invalid package energy')
            group.append((ns,uj))
        data.append(group)
    return (GATE[gate],DOWN[down],data) if native else ('fallback','fallback',data)


def exercise(root,exe,env,case,width,*,trial=None,passes=64,zone=None,limit=None,require_native=False,iq1=1,capped=False):
    pair = PAIRS[trial or 'signs263']
    _,flow,tickets,parallel = calls.SCHEDULES[case.schedule]
    require(not any(k.startswith(('DS4_','MAYA_')) for k in env),'unexpected Maya overrides')
    opts = dict(env,DS4_CPU_FLOW=str(flow),DS4_LANE_XQ=str(tickets),DS4_LANE_PAR_QUANT=str(parallel))
    require(cap.KEY not in env and not (capped and trial),'unexpected test selector in a benchmark')
    if capped:
        opts[cap.KEY]='1'
    argv = [case.layout,case.workers,case.banks,width,*pair,passes if trial else 0,zone if zone is not None else -1,iq1]
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    result = sp.run([exe,*map(str,argv)],cwd=root,env=opts,capture_output=True,timeout=900)
    lines = result.stderr.decode(errors='replace')
    require(result.returncode!=77,'AVX2 reader or its arithmetic check unavailable')
    require(result.returncode==0,'CPU comparison failed\n'+lines[-1024:])
    require(binary==hashlib.sha256(exe.read_bytes()).hexdigest(),'benchmark executable changed')
    gate,down,rows = verify(case,width,pair,passes if trial else 0,zone,limit,lines.splitlines(),
                            result.stdout,require_native=require_native,iq1=iq1,capped=capped)
    label='cap268' if capped else 'auto264'
    print(f'PASS  {label} {case.layout} {case.schedule} banks={case.banks} workers={case.workers} '
          f'width={width} iq1rows={iq1} IQ1={gate} IQ2={down} bytes={len(result.stdout)} per path',file=sys.stderr)
    digest = hashlib.sha256(result.stdout).hexdigest()
    report = ''
    if trial:
        report = calls.report(case,trial,passes,zone,gate,digest,binary,rows,
                              pair=tuple(ARMS[i] for i in pair),
                              selector={'automatic_iq2':down,'iq2_stream_width':width,'iq1_rows':iq1})
    return digest,report


def matrix(root,exe,env,require_native=None,*,compare_avx2=False):
    if require_native is None:
        require_native = platform.machine().lower() in ('x86_64','amd64')
    for case in (calls.Case('shared',15,4,16,'serial'),calls.Case('distinct',1,1,16,'tickets'),
                 calls.Case('mixed',4,1,16,'parallel'),calls.Case('shared',4,1,16,'split')):
        modes = (False,True) if compare_avx2 and require_native else (False,)
        digests = {exercise(root,exe,env,case,w,require_native=require_native,iq1=iq1,capped=capped)[0]
                   for capped in modes for iq1 in (1,0) for w in WIDTHS}
        require(len(digests)==1,'automatic calibration, ISA limit or IQ1 setting changed CPU output')
    for case in (calls.Case('fan-21',4,1,16,'tickets'),calls.Case('fan-3221',4,1,16,'split')):
        exercise(root,exe,env,case,2304,require_native=require_native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--llama',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--matrix',action='store_true',help='check representative layouts and both widths without timing')
    action.add_argument('--common',action='store_true',help='untimed check of 16 input-sharing patterns at the chosen width')
    action.add_argument('--run-native',choices=PAIRS,help='time nine brackets on an idle Linux x86-64 host')
    parser.add_argument('--require-native',action='store_true',help='reject fallback-only checks')
    parser.add_argument('--width',type=int,choices=WIDTHS,default=4096,help='IQ2 streaming calibration width')
    parser.add_argument('--iq1-rows',type=int,choices=(0,1),default=1,help='1 for XS sessions, 0 for bare HIP')
    parser.add_argument('--workers',type=int,default=15)
    parser.add_argument('--layout',choices=calls.LAYOUTS,default='shared')
    parser.add_argument('--schedule',choices=calls.SCHEDULES,default='serial')
    parser.add_argument('--banks',type=int,choices=(1,4),default=4)
    parser.add_argument('--passes',type=int,choices=(64,256),default=64)
    parser.add_argument('--rapl-zone',type=int,help='optional Linux RAPL package zone')
    args = parser.parse_args()
    limit = calls.preflight(args)
    native = platform.machine().lower() in ('x86_64','amd64')
    require(not args.require_native or native,'native AVX2 requires x86-64')
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(TOOLS.parent),'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-auto264-') as tmp:
        root = Path(tmp).resolve()
        env = dict(signs.build_env(root),GIT_CEILING_DIRECTORIES=str(root.parent))
        prepare(root,args.maya,args.llama,env)
        exe = build(root,env,args.jobs)
        if args.matrix:
            matrix(root,exe,env,native)
        elif args.common:
            for case in calls.common_cases(16):
                exercise(root,exe,env,case,args.width,require_native=native,iq1=args.iq1_rows)
        else:
            case = calls.Case(args.layout,args.workers,args.banks,16,args.schedule)
            _,out = exercise(root,exe,env,case,args.width,trial=args.run_native,passes=args.passes,
                             zone=args.rapl_zone,limit=limit,require_native=native,iq1=args.iq1_rows)
            sys.stdout.write(out)


if __name__=='__main__':
    main()
