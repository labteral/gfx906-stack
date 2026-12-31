#!/usr/bin/env python3
"""Exercise paired CPU output bands in the pinned Maya scheduler or check an audit."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require
from maya_cpu_offline import LLAMA, TOOLS, prepare, prepare_iq_probe, public_tree, unpack

PATCH = TOOLS/'maya-pair179.patch'
TAG = re.compile(r'ds4: pair179 on=([01]) batches=(\d{1,12}) entries=(\d{1,15}) saved=(\d{1,16})')
FLOW = re.compile(r'ds4: CPU flow check \(iq\): (\d+) calls, 0 differed')


def coverage(lines, active, flow=False):
    batches = entries = saved = parity = 0
    for line in lines:
        if 'ds4: CPU flow check (iq)' in line:
            m = FLOW.fullmatch(line.rstrip('\r\n'))
            require(m and int(m[1]) == parity+256, 'failed or missing CPU check')
            parity += 256
        if 'ds4: pair179' not in line:
            continue
        m = TAG.fullmatch(line.rstrip('\r\n'))
        require(m and int(m[1]) == active, 'wrong selection')
        n,e,s = map(int,m.groups()[1:])
        require(n == (1 if not batches else 256 if batches == 1 else batches+256), 'missing batch report')
        require(7*(n-batches) <= e-entries <= 128*(n-batches) and s == active*40*(e-n), 'invalid pairing count')
        batches,entries,saved = n,e,s
    require(batches >= 256, 'insufficient qualifying batches')
    require(not flow or parity >= batches, 'missing flow checks')
    return batches,entries,saved


def fixture(tmp,native):
    old,new = [(tmp/(k+'.inc')).read_text() for k in ('original','variant')]
    require(old[:old.index('        alignas(64) FlowCnt fc')] == new[:new.index('        // Experiment 179.')] and
            old[old.index('        if (flow_check)'):] == new[new.index('        if (flow_check)'):],
            'changed arithmetic or independent checks')
    resident_host(tmp)
    if not native:
        for name in ('original','variant'):
            path = tmp/(name+'.inc')
            body = path.read_text()
            hook = 'auto step2 = [&](int X, int j) {'
            require(body.count(hook) == 1, 'down band audit')
            path.write_text(body.replace(hook,hook+'\n            check_band(j);'))


def resident_host(tmp):
    host = (TOOLS/'maya_cpu_offline.cpp').read_text().split('struct Original : Host {',1)[0]
    host = host.replace('struct Host : Engine {', '''struct Host : Engine {
    bool store = false, copy_mode = true;
    const uint8_t* resident[384][3]{};''')
    host = host.replace('return en.src[r] + node', 'return (en.src[r] ? en.src[r] : resident[en.e][r]) + node')
    host += '''
bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(float));
}
'''
    (tmp/'host.inc').write_text(host)


def native_build(tmp,repo,env,source='maya_pair179.cpp'):
    unpack(repo.resolve(), LLAMA, tmp/'llama', env, 'ggml','cmake')
    prepare_iq_probe(tmp,env)
    shutil.copyfile(TOOLS/'maya_cpu_native.cmake',tmp/'CMakeLists.txt')
    (tmp/'maya_cpu_native.cpp').write_text('#define MAYA_REAL_IQ\n'+(TOOLS/source).read_text())
    for cmd in (['cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release','-DFETCHCONTENT_FULLY_DISCONNECTED=ON'],
                ['cmake','--build','build','--target','iq-check','-j','4']):
        sp.run(cmd,cwd=tmp,env=env,check=True,stdout=sys.stderr,timeout=600)
    return tmp/'build/iq-check'


def check(args):
    with tempfile.TemporaryDirectory(prefix='pair179-') as name:
        tmp = Path(name).resolve()
        env = {k:v for k,v in os.environ.items() if not k.startswith(('DS4_','MAYA_','GIT_'))}
        env.update(TMPDIR=str(tmp), HOME=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp/'cache'),
                   GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',GIT_CEILING_DIRECTORIES=str(tmp.parent),
                   GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='file',LC_ALL='C')

        def run(cmd, extra=None, tag=None):
            p = sp.run(cmd,cwd=tmp,env={**env,**(extra or {})},text=True,capture_output=True,timeout=180)
            if p.returncode or p.stderr != (tag or ''):
                print(p.stderr[-1600:],file=sys.stderr)
                raise ValueError(f'{Path(cmd[0]).name} exit {p.returncode} or unexpected diagnostics')
            return p.stdout

        path,headers = public_tree(tmp,args.maya.resolve(),env,bool(args.native))
        prepare(tmp,path,headers,run,args.sanitize == 'thread',PATCH)
        fixture(tmp,args.native)
        if args.native:
            exe = native_build(tmp,args.native,env)
        else:
            flags = ['-O1','-fsanitize='+args.sanitize,'-fno-sanitize-recover=all','-fno-omit-frame-pointer'] \
                    if args.sanitize else ['-O2']
            exe = tmp/'pair'
            run([args.cxx,'-std=c++20','-Wall','-Wextra','-Werror','-pthread',*flags,'-I',tmp,
                 TOOLS/'maya_pair179.cpp','-o',exe])
        on = dict(DS4_TEST_PAIR179='1')
        audit = dict(DS4_TEST_PAIR179_AUDIT='1')
        configs = [('active',on),('active',{**on,'DS4_LANE_XQ':'1'}),('control',{})]
        if not args.native:
            configs += [('active',{**on,'DS4_LANE_LPT':'0','DS4_LANE_PAR_QUANT':'1'}),
                        ('active',{**on,'DS4_CPU_FLOW_CHECK':'1'}),('guards',on),
                        ('control',{'DS4_TEST_PAIR179':'01'}),('control',{'DS4_TEST_PAIR179':'1 '}),
                        ('control',{**on,'DS4_CPU_FLOW':'0'}),('control',{**on,'DS4_LANE_JOBS':'64'}),
                        ('active',{**on,**audit}),('control',{**audit,'DS4_TEST_PAIR179':'0'})]
        totals = [0]*4
        for mode,extra in configs:
            expected = None
            if extra.get('DS4_TEST_PAIR179_AUDIT'):
                value = int(mode == 'active')
                expected = f'ds4: pair179 on={value} batches=1 entries=7 saved={240*value}\n'
            result = run([exe,mode],extra,expected)
            rows = [list(map(int,r)) for r in csv.reader(result.splitlines())]
            require([r[0] for r in rows] == [19,16], 'down format')
            for td,cases,active,values,removed in rows:
                if mode == 'active':
                    sizes = [6,7,8,15,16]+([] if args.native else [31,96,128,7,7,7])
                    require((cases,active,values,removed) == (len(sizes),len(sizes)-1,
                            5120*sum(sizes),40*sum(n-1 for n in sizes if n>=7)), 'active count')
                else:
                    require((cases,active,values,removed) ==
                            ((13,0,92*5120,0) if mode=='guards' else (1,0,7*5120,0)), 'fallback')
                totals = [a+b for a,b in zip(totals,(cases,active,values,removed))]
        print('PASS ', 'native' if args.native else 'synthetic', 'cases, paired, FP32 values, saved', *totals)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya',type=Path)
    mode.add_argument('--log',type=Path)
    ap.add_argument('--cxx',default='c++')
    ap.add_argument('--native',type=Path)
    ap.add_argument('--sanitize',choices=['address,undefined','thread'])
    ap.add_argument('--control',action='store_true')
    ap.add_argument('--check-flow',action='store_true')
    args = ap.parse_args()
    if args.log:
        require(not args.native and not args.sanitize, 'build options require --maya')
        with args.log.open(errors='replace') as stream:
            print('batches, entries, saved', *coverage(stream,not args.control,args.check_flow))
    else:
        require(not args.control and not args.check_flow, 'audit options require --log')
        require(not args.native or not args.sanitize, 'sanitize the synthetic fixture separately')
        check(args)
