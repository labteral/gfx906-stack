#!/usr/bin/env python3
"""Check the optional fused CPU down and weighted output in a temporary build."""
import argparse
import difflib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require
from maya_cpu_offline import PIN, TOOLS, prepare, public_tree, slice_code
from maya_pair179 import native_build
from maya_route190 import function

PATCH = TOOLS/'maya-sum204.patch'
TARGET = 'src/ds4/ds4_model.cu'
TAG = re.compile(r'ds4: sum204 on=([01]) batches=(\d+) entries=(\d+) groups=(\d+)')


def coverage(lines, active):
    n = e = g = 0
    for line in lines:
        if 'ds4: CPU flow check (iq)' in line:
            require(re.fullmatch(r'ds4: CPU flow check \(iq\): [1-9]\d* calls, 0 differed',line.rstrip('\r\n')),
                    'CPU flow mismatch')
        if 'ds4: sum204' not in line:
            continue
        m = TAG.fullmatch(line.rstrip('\r\n'))
        require(m and int(m[1])==active,'wrong mode or failed CPU comparison')
        batches,entries,groups = map(int,m.groups()[1:])
        require(batches==(1 if n==0 else 256 if n==1 else n+256),'missing or repeated batch')
        k = batches-n
        require(2*k<=groups-g<=6*k and 7*k<=entries-e<=6*(groups-g),'impossible CPU groups')
        n,e,g = batches,entries,groups
    require(n>=256,'too few qualifying batches')
    return n,e,g


def fixture(tmp, repo, env, run, native, tsan):
    path, headers = public_tree(tmp,repo,env,native)
    old = path.read_text()
    git = ['git','-C',path.parents[2],'apply','--no-index','--whitespace=error']
    run([*git,PATCH])
    new = path.read_text()
    run([*git,'--reverse',PATCH])
    require(path.read_text()==old,'patch reversal')
    before, after = [slice_code(code,'    void cpu_experts_iq(', '    // ... a layer of both (MXFP4')
                     for code in (old,new)]
    # Reuse the pinned pool, activation types and isolated IQ extractor. No
    # changes to the other entry points enter this partial translation unit.
    isolated = old.replace(before,after)
    partial = tmp/'isolated.patch'
    partial.write_text(''.join(difflib.unified_diff(old.splitlines(True),isolated.splitlines(True),
                                                   'a/'+TARGET,'b/'+TARGET)))
    prepare(tmp,path,headers,run,tsan,partial)
    require((tmp/'variant.inc').read_text()==after,'wrong IQ body')
    for s in ('cpu_experts_iq(l, x, ents, ldx, ord, sum204);',
              'cpu_experts_mx(l, x, ents, ldx, ord, sum204);',
              'cpu_experts(l, &r.x[0][0], ents, (size_t) kMaxDim, po, allow204 ? &sum204 : nullptr);'):
        require(new.count(s)==1,'missing CPU dispatch')
    publication = '            std::atomic_thread_fence(std::memory_order_release);\n            *(volatile unsigned*) &rp.seq = next;'
    require(new.count(publication)==1 and old.split(publication)[-1]==new.split(publication)[-1],
            'changed reply publication')
    require(new.index('run_nodes(xq_n + J0 + ne + (active204') < new.index('sum204->done = true;')
            < new.index('!own && !sum204.done') < new.index(publication),'premature publication')
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Original : Host {',1)[0]
    host = host.replace('struct Host : Engine {', '''struct Host : Engine {
    bool store = false, copy_mode = true;
    const uint8_t* resident[384][3]{};''')
    host = host.replace('return en.src[r] + node', 'return (en.src[r] ? en.src[r] : resident[en.e][r]) + node')
    # A row's result must depend on its bytes, not on the numbering of a
    # temporary submatrix. Check exact band offsets separately in the fixture.
    host = host.replace('j + (r0 / 8) % sizeof(Block)','j + 4')
    host = host.replace('(r * 65537u) ^ d[r * f.d_row]','d[r * f.d_row + 1] ^ (d[r * f.d_row + 11] << 16)')
    hdr = (headers/'ds4_kernels.cuh').read_text()
    reply = function(hdr,'struct Resp {')+';'
    constants = [re.search(r'^constexpr int '+s+r' = \d+;',hdr,re.M)[0] for s in ('kMaxDim','kPicks')]
    args = slice_code(new,'    struct Sum204 {','    // (the lane')
    (tmp/'host.inc').write_text(host+'\n'+'\n'.join([*constants,reply,args]))
    ex = run(['git','-C',repo,'show',PIN+':src/kernels/cpu/exl3_cpu.cpp'])
    weighted = function(ex,'void exl3_cpu_weighted_sum(')
    # The full EXL3 unit has unguarded x86 references on ARM. Use the exact
    # portable weighted sum there and the full dispatch in x86 native builds.
    (tmp/'weighted.inc').write_text(weighted[:weighted.index('{')]+';\n#ifndef SUM204_FULL_EXL3\n'+weighted+'\n#endif\n')
    for name,src in (('original',old),('variant',new)):
        tail = slice_code(src,'                    for (int t = 0; !own &&', '                    st.cpu_ms')
        (tmp/(name+'_tail.inc')).write_text(tail)
    if not native:
        # Count consumption after each quant barrier and before touching its band.
        label = 'gg::iq_cpu_down(fm, down, &act, 1, &y, 0, 64);'
        require(after.count(label)==1,'missing local projection')
        (tmp/'variant.inc').write_text(after.replace(label,'observe(sl,row,down,act,fc[sl].q.load());\n'+label))


def check(args):
    with tempfile.TemporaryDirectory(prefix='sum204-') as name:
        tmp = Path(name).resolve()
        env = {k:v for k,v in os.environ.items() if not k.startswith(('DS4_','MAYA_','GIT_'))}
        env.update(TMPDIR=str(tmp),HOME=str(tmp),CLANG_MODULE_CACHE_PATH=str(tmp/'cache'),
                   GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',GIT_CEILING_DIRECTORIES=str(tmp.parent),
                   GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='file',LC_ALL='C')

        def run(cmd, extra=None, expected=''):
            p = sp.run(cmd,cwd=tmp,env={**env,**(extra or {})},text=True,capture_output=True,timeout=240)
            if p.returncode or p.stderr != expected:
                print(p.stderr[-2000:],file=sys.stderr)
                raise ValueError(f'{Path(cmd[0]).name} exit {p.returncode} or unexpected diagnostics')
            return p.stdout

        fixture(tmp,args.maya.resolve(),env,run,bool(args.native),args.sanitize=='thread')
        if args.native:
            exe = native_build(tmp,args.native,env,'maya_sum204.cpp')
        else:
            flags = ['-O1','-fsanitize='+args.sanitize,'-fno-sanitize-recover=all','-fno-omit-frame-pointer'] \
                    if args.sanitize else ['-O2']
            exe = tmp/'sum'
            run([args.cxx,'-std=c++20','-Wall','-Wextra','-Werror','-pthread','-ffp-contract=off',*flags,
                 '-I',tmp,TOOLS/'maya_sum204.cpp','-o',exe])
        on = dict(DS4_TEST_SUM204='1')
        audit = dict(DS4_TEST_SUM204_AUDIT='1')
        if args.timings:
            result = run([exe,'time'],on)
            rows = [list(map(int,r.split(','))) for r in result.splitlines()]
            require([r[:4] for r in rows]==[[td,t,t+5,i] for td in (19,16) for t in range(2,7)
                                           for i in range(24)] and
                    all(len(r)==6 and min(r[-2:])>0 for r in rows),'timing matrix')
            print('down_type,width,experts,pair,control_ns,fused_ns')
            print(result,end='')
            return
        configs = [('active',on),('active',{**on,'DS4_LANE_XQ':'1'}),('control',{}),
                   ('active',{**on,**audit}),('control',audit)]
        if not args.native:
            configs += [('active',{**on,'DS4_LANE_LPT':'0','DS4_LANE_PAR_QUANT':'1'}),
                        ('active',{**on,'DS4_CPU_FLOW_CHECK':'1'}),('guards',on),
                        ('control',{'DS4_TEST_SUM204':'01'}),('control',{'DS4_TEST_SUM204':'1 '}),
                        ('control',{**on,'DS4_CPU_FLOW':'0'}),('control',{**on,'DS4_LANE_JOBS':'64'})]
        totals = [0]*4
        for mode,extra in configs:
            expected = ''
            if extra.get('DS4_TEST_SUM204_AUDIT'):
                expected = f'ds4: sum204 on={int(mode=="active")} batches=1 entries=7 groups=2\n'
            result = run([exe,mode],extra,expected)
            rows = [list(map(int,r.split(','))) for r in result.splitlines()]
            require([r[0] for r in rows]==[19,16],'missing output format')
            for td,cases,active,values,removed in rows:
                require(cases>0 and values>0 and (active>0)==(mode=='active') and
                        (removed>0)==(active>0),'wrong coverage')
                totals = [a+b for a,b in zip(totals,(cases,active,values,removed))]
        print('PASS ', 'native' if args.native else 'synthetic', 'cases, fused, final FP32 values, saved jobs',*totals)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    task = ap.add_mutually_exclusive_group(required=True)
    task.add_argument('--maya',type=Path)
    task.add_argument('--audit-log',type=Path)
    ap.add_argument('--control',action='store_true',help='expect control audit records')
    ap.add_argument('--timings',action='store_true',help='time paired native calls after warm-up')
    ap.add_argument('--cxx',default=os.environ.get('CXX','c++'))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--native',type=Path)
    mode.add_argument('--sanitize',choices=['address,undefined','thread'])
    args = ap.parse_args()
    if args.audit_log:
        require(not (args.native or args.sanitize or args.timings),'incompatible log options')
        with args.audit_log.open() as stream:
            print('PASS  audited batches, entries, groups',*coverage(stream,int(not args.control)))
    else:
        require(not args.control and (not args.timings or args.native),'timings require native code')
        check(args)
