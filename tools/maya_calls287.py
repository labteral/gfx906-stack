#!/usr/bin/env python3
"""Compare original rows and two resident readers on whole synthetic Maya CPU calls."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_calls256 as calls
import maya_cpu_offline as cpu
import maya_planes233 as planes
from maya_cpu_offline import TOOLS, require, slice_code
from maya_hip_build import build_env
from maya_iq1_single import prepare as single
from maya_prepare import COPY_BASES, READER_CONTROLS, TRIALS, inventory, overlay, patch
from maya_share253 import isolate_emulation, modified


def prepare(root,maya,llama,env,kind):
    def run(cmd):
        return sp.run(cmd,cwd=root,env=env,stdout=sp.PIPE,check=True,timeout=180)
    single(maya.resolve(),root,run)
    path,folder = cpu.public_tree(root,maya.resolve(),env,True)
    cpu.lane_files(root,path.read_bytes(),folder,False)
    cpu.unpack(llama.resolve(),cpu.LLAMA,root/'llama',env,'ggml','cmake')
    patch(root,'maya-rounds142.patch')
    initial = inventory(root/'maya')
    trial = TRIALS[kind]
    flags = ['-DDS4_TEST_PLANES233=1']
    if kind=='duo290':
        flags.append('-DDS4_TEST_READ286=1')
    switch = '-DDS4_TEST_DUO290=1' if kind=='duo290' else '-DDS4_TEST_READ286=1'
    require(trial.flags('control','CXX')==flags and trial.flags('trial','CXX')==flags+[switch],
            'reader flags changed')
    overlay(root,trial)
    source = path.read_text()
    kernel = (folder/'ds4_iq_cpu.cpp').read_text()
    header = folder/'ds4_gguf_cpu.hpp'
    shutil.copyfile(header,root/header.name)
    planes.startup_source(source,kernel,root)
    planes.copy_source(source,kernel,header.read_text(),root,True)
    for name in trial.headers():
        shutil.copyfile(folder/name,root/name)
    # Use the same entry lookup, row dispatch and completion protocol as the pilot.
    entry = slice_code(source,'    const uint8_t* ent_part(', '    // a copy\'s NH parts')
    body = slice_code(source,'    void cpu_experts_iq(', '    // ... a layer of both (MXFP4')
    require(body.count('pick233(en,X)')==2 and 'return mx_part_ptr(l, en.e, r, X);' in entry,
            'lost copy or resident dispatch')
    (root/'entry287.inc').write_text(entry)
    (root/'call.inc').write_text(body)
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Original : Host {',1)[0]
    host = modified(host,'struct Layer {','struct Layer {\n    bool mtp=false;\n    int k_exp=6,n_exp=384;')
    host = modified(host,'n_mtp = 3;', 'n_mtp = 3, n_exp = 384;')
    (root/'host254.inc').write_text(host)
    data = (TOOLS/'maya_cpu_native.cpp').read_text()
    weights = slice_code(data,'struct Native {','    void test(')+'};\n'
    (root/'weights254.inc').write_text(calls.weights(weights))
    # Non-x86 builds use the packed-reader oracle with ggml's real descriptor.
    decl = root/'decl.inc'
    text = decl.read_text()
    decl.write_text('using ::maya::ds4::gguf::IqCpu;\n'+text[text.index('struct Packed233;'):])
    parts = (TOOLS/'maya_planes233.cpp').read_text().split('struct Ent {',1)[0]
    symbol = planes.COPY_DEFS.get(COPY_BASES[kind])
    if symbol:
        parts = f'#define {symbol} DS4_TEST_PLANES233\n'+parts
    (root/'emulated287.inc').write_text(modified(parts,'unsigned originals=0;','std::atomic<unsigned> originals{0};'))
    support = (root/'maya_iq1_single.cpp').read_text()
    (root/'support.inc').write_text(support[:support.index('void check(const Case& c) {')]+'}\n')
    isolate_emulation(root)
    shutil.copyfile(TOOLS/'maya_cpu_native.cmake',root/'CMakeLists.txt')
    for name in ('maya_calls287.cpp','maya_calls256_probe.cpp','maya_calls256.hpp','maya_banks.hpp'):
        shutil.copyfile(TOOLS/name,root/name)
    return initial


def build(root,env,jobs,kind):
    for cmd in (['cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release',
                 '-DFETCHCONTENT_FULLY_DISCONNECTED=ON','-DCOPIES287=ON',
                 '-DDUO290='+('ON' if kind=='duo290' else 'OFF')],
                ['cmake','--build','build','--target','copies287','-j',str(jobs)]):
        sp.run(cmd,cwd=root,env=env,check=True,stdout=sys.stderr,timeout=600)
    return tuple(root/'build'/name for name in ('control287','trial287'))


PAIRS = {'copy':('stock','base'), 'decoder':('base','early'), 'combined':('stock','early')}


def coverage(case,policy):
    require(policy in ('all','first','stock','store'),'unknown selection')
    if policy=='stock':
        return 0,0
    if policy=='first':
        return case.banks,case.banks
    singles = 2 if case.layout=='mixed' else case.groups
    return case.groups*case.banks,0 if policy=='store' else singles*case.banks


def check(case,kind,policy,early,passes,energy,lines,raw):
    layout = COPY_BASES[kind]
    size = planes.LAYOUTS[layout][1]
    copies,picked = coverage(case,policy)
    full = case.td==19
    markers = []
    if copies:
        payload = copies*size*46080*(3 if full else 2)
        markers.append(f'ds4: {layout} ready full={copies*full} mixed={copies*(not full)} skipped=0 bytes={payload}')
    reader = f'early=1 pair={int(early)}' if kind=='duo290' else f'early={int(early)}'
    markers.append(f'copies287 policy={policy} {reader} picked={picked}')
    if picked:
        markers.append(f'ds4: {layout} selected gate_up')
        if full:
            markers.append(f'ds4: {layout} selected down')
    prefixes = ('copies287',*(f'ds4: {name}' for name in planes.LAYOUTS))
    require([line for line in lines if line.startswith(prefixes)]==markers,
            'wrong copy count, build, selection or projection')
    # No index or shared-input reader may be active. Reuse the job, timing,
    # bank completeness, last-output and FMA checks of the stock lane.
    return calls.inspect(case,'stock',passes,energy,lines,raw)


def exercise(root,binaries,env,case,kind,*,policy='all',trial=None,passes=64,zone=None,limit=None,
             store=False):
    require(policy in ('all','first') and (not store or not trial),'bad policy or timed fallback')
    def hashes():
        return tuple(sha256(path.read_bytes()).hexdigest() for path in binaries)
    stamps = hashes()
    require(len(stamps)==2 and stamps[0]!=stamps[1],'expected two distinct executables')
    _,flow,tickets,parallel = calls.SCHEDULES[case.schedule]
    ref = mode = None
    profiles = {}

    def run(arm,timed=False,*,bypass=False):
        nonlocal ref,mode
        early = arm=='early'
        selection = 'store' if bypass else ('stock' if arm=='stock' else policy)
        # Keep the exact same file on the original-row control, even when
        # its copy switch is disabled. The bypass check populates every slot.
        count = 1 if policy=='first' and not bypass else case.groups
        if count not in profiles:
            # One synthetic layer per bank. Synthetic down types come from the case.
            data,_ = planes.encoded([(i,e) for i in range(case.banks) for e in range(count)],kind)
            path = root/f'mask-{kind}-{case.banks}-{count}'
            if not path.exists():
                planes.save(path,data)
            profiles[count] = path,data
        path,data = profiles[count]
        require(path.read_bytes()==data,'synthetic mask changed')
        opts = TRIALS[kind].settings('trial' if early else 'control')
        opts.update(DS4_TEST_PLANES233_FILE=str(path), DS4_TEST_PLANES233=str(int(arm!='stock')),
                    DS4_CPU_FLOW=str(flow),DS4_LANE_XQ=str(tickets),DS4_LANE_PAR_QUANT=str(parallel),
                    DS4_FAST_IQ2XXS='0')
        n = passes if timed else 0
        z = zone if timed and zone is not None else -1
        args = [selection,case.layout,case.workers,case.banks,case.td,n,z]
        p = sp.run([binaries[int(early)],*map(str,args)],cwd=root,env={**env,**opts},
                   capture_output=True,timeout=300)
        lines = p.stderr.decode(errors='replace')
        require(p.returncode!=77,'native fused IQ1_S path unavailable')
        require(p.returncode==0,'CPU call failed\n'+lines[-1024:])
        fma,ns,uj = check(case,kind,selection,early,n,z>=0,lines.splitlines(),p.stdout)
        require(z<0 or (limit and 0<uj<limit),'energy counter range')
        require(mode in (None,fma),'inconsistent FMA modes')
        mode = fma
        if ref is None:
            ref = p.stdout
        require(p.stdout==ref,'different CPU results, padding or sentinel')
        return ns,uj

    for arm in ('stock','base','early'):
        run(arm)
    if store:
        for arm in ('base','early'):
            run(arm,bypass=True)
    tag = 'emulated' if platform.machine().lower() not in ('x86_64','amd64') else 'native'
    copied,picked = coverage(case,policy)
    print(f'PASS  {tag} {kind} {case.layout} {case.schedule} banks={case.banks} td={case.td} '
          f'workers={case.workers} FMA={mode} bytes={len(ref)} policy={policy} '
          f'picked={picked}/{copied} store_check={int(store)}',file=sys.stderr)
    if not trial:
        require(stamps==hashes(),'test executable changed')
        return ''
    before,after = PAIRS[trial]
    samples = [[run(arm,True) for arm in (before,after,before)] for _ in range(9)]
    require(stamps==hashes(),'benchmark executable changed')
    names = dict(stock='stock',base=READER_CONTROLS[kind],early=kind)
    extra = dict(trial_binary_sha256=stamps[int(after=='early')],policy=policy,
                 copies=copied,picked=picked,mask_sha256=sha256(profiles[copied//case.banks][1]).hexdigest())
    return calls.report(case,trial,passes,zone,mode,sha256(ref).hexdigest(),stamps[0],samples,
                        pair=(names[before],names[after]),reader=extra)


def matrix():
    yield calls.Case('fan-21',15,4,19,'serial'),'all',False
    yield calls.Case('mixed',4,1,19,'tickets'),'all',True
    yield calls.Case('fan-3221',4,1,16,'parallel'),'first',False
    yield calls.Case('fan-1',1,1,16,'split'),'all',False


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--llama',type=Path,required=True)
    parser.add_argument('--reader',choices=READER_CONTROLS,required=True)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--require-native',action='store_true')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run-native',choices=PAIRS,help='time nine brackets on an idle x86-64 Linux host')
    action.add_argument('--matrix',action='store_true',help='check bank, schedule and fallback coverage')
    action.add_argument('--common',action='store_true',help='check 16 input patterns with both down types')
    parser.add_argument('--policy',choices=('first','all'),default='all')
    parser.add_argument('--layout',choices=calls.LAYOUTS,default='fan-21')
    parser.add_argument('--down',choices=('IQ1_S','IQ2_XXS'),default='IQ1_S')
    parser.add_argument('--schedule',choices=calls.SCHEDULES,default='serial')
    parser.add_argument('--workers',type=int,default=15)
    parser.add_argument('--banks',type=int,choices=(1,4),default=4)
    parser.add_argument('--passes',type=int,choices=(64,256),default=64)
    parser.add_argument('--rapl-zone',type=int)
    args = parser.parse_args()
    limit = calls.preflight(args)
    if args.require_native:
        require(platform.machine().lower() in ('x86_64','amd64'),'native AVX2 requires x86-64')
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(TOOLS.parent),'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-copies287-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        original = prepare(root,args.maya,args.llama,env,args.reader)
        binaries = build(root,env,args.jobs,args.reader)
        overlay(root,TRIALS[args.reader],reverse=True)
        require(inventory(root/'maya')==original,'incomplete source reversal')
        if args.matrix:
            cases = matrix()
        elif args.common:
            cases = ((c,args.policy,False) for td in (19,16) for c in calls.common_cases(td))
        else:
            case = calls.Case(args.layout,args.workers,args.banks,19 if args.down=='IQ1_S' else 16,args.schedule)
            cases = [(case,args.policy,False)]
        for case,policy,store in cases:
            sys.stdout.write(exercise(root,binaries,env,case,args.reader,policy=policy,trial=args.run_native,
                                      passes=args.passes,zone=args.rapl_zone,limit=limit,store=store))


if __name__=='__main__':
    main()
