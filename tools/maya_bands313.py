#!/usr/bin/env python3
"""Check smaller final CPU jobs for calls to one resident DeepSeek expert."""
import argparse
import csv
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import TOOLS, prepare, public_tree, require
from maya_hip_build import build_env
from maya_pair179 import native_build, resident_host
from maya_share253 import modified

PATCH = TOOLS/'maya-bands313.patch'
SWITCH = 'DS4_TEST_BANDS313'
AUDIT = SWITCH+'_AUDIT'
MARKER = re.compile(r'ds4: bands313 on=([01]) calls=([0-9]+) jobs=([0-9]+)')


def audit(text, enabled, minimum=256):
    last = 0
    for line in text.splitlines():
        if 'ds4: bands313' not in line:
            continue
        m = MARKER.fullmatch(line)
        require(m and int(m[1])==enabled and int(m[3])==(101 if enabled else 117),
                'invalid row schedule or audit state')
        expected = 1 if not last else 256 if last==1 else last+256
        require(int(m[2])==expected, 'missing, repeated or out-of-order count')
        last = expected
    require(last>=minimum, 'insufficient qualifying CPU calls')
    return last


def fixture(root, native):
    resident_host(root)
    if native:
        return
    host = root/'host.inc'
    # The synthetic down operator sampled an activation using the *start* of
    # a job. Sample by absolute output row instead so splitting a job keeps
    # its result invariant. Native results use Maya and ggml unchanged.
    code = modified(host.read_text(),'r1 - r0 <= 64','r1 - r0 <= 96')
    start = code.index('        uint32_t mix = 1;')
    end = code.index('\n    }\n}',start)
    code = code[:start]+'''        for (int r = r0; r < r1; ++r) {
            uint32_t mix = 1;
            for (size_t j = 0; j < f.h_bytes; j += sizeof(Block))
                mix = mix * 33u + h[j + (r / 8) % sizeof(Block)];
            out[t][r] = float((mix ^ (r * 65537u) ^ d[r * f.d_row]) & 0x00ffffffu);
        }'''+code[end:]
    host.write_text(code)
    for name in ('original','variant'):
        path = root/(name+'.inc')
        text = path.read_text()
        for gate, hook in (('true','const void* ap[gg::kMxCpuMaxN];'),
                           ('false','const void* hp[gg::kMxCpuMaxN];')):
            text = modified(text,hook,'visit('+gate+',r0,r1);\n            '+hook)
        path.write_text(text)


def run_cases(root, env, exe, native):
    on = {SWITCH:'1'}
    configs = [('active',on), ('guards',on), ('off',{}), ('active',{**on,AUDIT:'1'}),
               ('off',{SWITCH:'0',AUDIT:'1'}), ('off',{**on,'DS4_LANE_WAVE':'1'})]
    if not native:
        configs += [('off',{SWITCH:'01'}),('off',{SWITCH:'1 '}),('active',{**on,'DS4_CPU_FLOW_CHECK':'1'})]
        configs += [('off',{**on,key:value}) for key,value in
                    (('DS4_CPU_FLOW','0'),('DS4_LANE_JOBS','64'),('DS4_LANE_WAVE','0'),
                     ('DS4_LANE_XQ','1'),('DS4_LANE_PAR_QUANT','1'))]
    total = [0]*4
    for mode, flags in configs:
        use = dict(env,DS4_FAST_IQ1S='0',DS4_FAST_IQ2XXS='0',DS4_IQ_OWN='1',DS4_IQ_AVX2='1',**flags)
        p = sp.run([exe,mode],cwd=root,env=use,capture_output=True,text=True,timeout=240)
        require(p.returncode==0, f'CPU test failed for {mode} {flags} '+p.stderr[-1500:])
        if flags.get(AUDIT):
            require(audit(p.stderr,mode=='active',1)==1, 'fixture should emit one audit count')
        else:
            require('ds4: bands313' not in p.stderr, 'unexpected instrumentation')
        result = [tuple(map(int,r)) for r in csv.reader(p.stdout.splitlines())]
        expect = {'active':(5,5,5*5120,80*(1+int('DS4_CPU_FLOW_CHECK' in flags))),
                  'guards':(15,0,17*5120,0),'off':(1,0,5120,0)}[mode]
        require(result==[(t,*expect) for t in (19,16)], 'missing format, row checks or jobs')
        total = [a+2*b for a,b in zip(total,expect)]
    print('PASS ', 'linked' if native else 'synthetic', *total, 'cases, selected, floats, jobs saved')


def check(opt):
    with tempfile.TemporaryDirectory() as name:
        root = Path(name).resolve()
        env = build_env(root)
        env['GIT_CEILING_DIRECTORIES'] = str(root)
        def run(cmd):
            sp.run(cmd,check=True,cwd=root,env=env,timeout=180)
        model, folder = public_tree(root,opt.maya,env,bool(opt.native))
        prepare(root,model,folder,run,opt.sanitize=='thread',PATCH)
        fixture(root,bool(opt.native))
        if opt.native:
            exe = native_build(root,opt.native,env,'maya_bands313.cpp')
        else:
            flags = ['-O1','-fsanitize='+opt.sanitize,'-fno-sanitize-recover=all','-fno-omit-frame-pointer'] \
                    if opt.sanitize else ['-O2']
            exe = root/'bands313'
            run([opt.cxx,'-std=c++20','-Wall','-Wextra','-Werror','-pthread',*flags,
                 '-I',root,TOOLS/'maya_bands313.cpp','-o',exe])
        run_cases(root,env,exe,opt.native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path)
    parser.add_argument('--native',type=Path,help='link the pinned llama.cpp implementation')
    parser.add_argument('--sanitize',choices=('address,undefined','thread'))
    parser.add_argument('--cxx',default='c++')
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--enabled',type=int,choices=(0,1))
    opt = parser.parse_args()
    require(bool(opt.maya)!=bool(opt.audit),'choose the source checkout or an audit')
    require((opt.enabled is not None)==bool(opt.audit),'audit requires the expected state')
    require(not (opt.native and opt.sanitize) and not (opt.audit and (opt.native or opt.sanitize)),
            'select one verification mode')
    if opt.audit:
        print('PASS  eligible calls through',audit(opt.audit.read_text(),opt.enabled))
    else:
        check(opt)


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,sp.SubprocessError) as err:
        sys.exit('FAIL  '+str(err))
