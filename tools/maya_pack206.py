#!/usr/bin/env python3
"""Check DSpark readback with a simulated asynchronous stream or verify one audit log."""
import argparse
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require
from maya_cpu_offline import public_tree, slice_code

PATCH = Path(__file__).with_name('maya-pack206.patch')
FLAG = 'DS4_TEST_PACK206'
TAG = re.compile(r'ds4: pack206 on=([01]) stages=(\d+) words=(\d+) calls=(\d+) bytes=(\d+)')


def coverage(lines, active):
    n = w = 0
    for line in lines:
        if 'ds4: pack206' not in line:
            continue
        m = TAG.fullmatch(line.rstrip('\r\n'))
        require(m and int(m[1])==active,'wrong mode or mismatch')
        stages,words,calls,size = map(int,m.groups()[1:])
        require(stages==(1 if n==0 else 256 if n==1 else n+256),'missing or repeated stage interval')
        require(stages-n<=words-w<=5*(stages-n) and (n>0 or words==1),'word count')
        require((calls,size)==((stages,4*words) if active else (2*stages,44*stages)),'transfer totals')
        n,w = stages,words
    require(n>=256,'too few qualifying stages')
    return n,w


def extract(tmp,maya,env):
    path,folder = public_tree(tmp,maya,env,False)
    before = path.read_text()
    git = ['git','apply','--no-index','--whitespace=error']
    sp.run([*git,PATCH],cwd=path.parents[2],env=env,check=True)
    after = path.read_text()
    sp.run([*git,'--reverse',PATCH],cwd=path.parents[2],env=env,check=True)
    require(before==path.read_text(),'inexact reversal')
    head = '            int lim = T;\n            if (max_drafts > 0)'
    tail = '        } else if (mk) {'
    require(before.count(head)==after.count(head)==1,'unexpected loop count')
    a,b = [slice_code(text,head,tail) for text in (before,after)]
    require(before.replace(a,b)==after,'edit outside the lazy head')
    for s in ('dalloc(d, d_ints, 64, err)','dalloc(d, d_confv, kWin, err)',
              'halloc(h_idx, (size_t) kWin * kPicks, err)','halloc(h_w, (size_t) kWin * kPicks, err)',
              'const bool lazy = draft_lazy && hg.size() == 1 && dump_d == nullptr',
              'const bool par_draft = !lazy && mk', 'h_idx[0] = y;',
              'if (chain_mode > 0 && par_draft && !lazy'):
        require(s in before,'changed memory or control contract')
    kernels = (folder/'ds4_kernels.cu').read_text()
    score = slice_code(kernels,'confidence_kernel(const float*','// ---------------------------------------------------------------- engram')
    for s in ('const int t = blockIdx.x;', 'tok[t] * R;', 'if (threadIdx.x == 0) out[t] ='):
        require(s in score,'changed score dependencies')
    require(score.count('tok[')==score.count('out[')==1,'unexpected scoring operands')
    for name,code in (('original',a),('candidate',b)):
        (tmp/(name+'.inc')).write_text(code+"""
            result.length=made;
            result.kept=keep;
            result.scored=nc;
            result.cumulative=std::bit_cast<unsigned>(cum);
            std::copy_n(h_idx,made+1,result.tokens.data());
            std::copy_n(h_w,nc,result.scores.data());
""")


def simulate(args):
    with tempfile.TemporaryDirectory(prefix='pack206-') as name:
        tmp = Path(name).resolve()
        env = {k:v for k,v in os.environ.items() if not k.startswith(('DS4_','MAYA_','GIT_'))}
        env.update(TMPDIR=str(tmp),HOME=str(tmp),GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',
                   GIT_CEILING_DIRECTORIES=str(tmp.parent),GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='file',LC_ALL='C')
        extract(tmp,args.maya,env)
        flags = ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-g'] if args.sanitize else []
        sp.run([args.cxx,'-std=c++20','-O2','-Wall','-Wextra','-Werror','-ffp-contract=off','-UNDEBUG',
                *flags,'-I',tmp,PATCH.with_name('maya_pack206.cpp'),'-o','check'],env=env,cwd=tmp,check=True)
        for value,audit in [(None,False),('01',False),('1 ',False),('0',True),('1',True),('1',False)]:
            active = int(value=='1')
            settings = {FLAG:value} if value is not None else {}
            if audit:
                settings[FLAG+'_AUDIT']='1'
            p = sp.run(['./check','active' if active else 'control'],env={**env,**settings},cwd=tmp,
                       text=True,capture_output=True,timeout=90)
            if p.returncode:
                raise ValueError(p.stderr[-500:])
            stats = list(map(int,p.stdout.split()))
            require(stats==([13247,13235,25497,1121868,251232] if active else [13247,0,0,0,0]),
                    'stage fixture coverage changed')
            if audit:
                n,w = coverage(p.stderr.splitlines(),active)
                if active:
                    require(n<=stats[2]<n+256 and 4*w<=stats[4]<=4*(w+255*5),'audit cross-check')
            else:
                require(not p.stderr,'unexpected diagnostics')
            print('PASS  switch',repr(value),'audit',int(audit),'cases, packed, stages, original bytes, packed bytes',
                  *stats)
        for mode in ('fault','corrupt'):
            p = sp.run(['./check',mode],cwd=tmp,env={**env,FLAG:'1',FLAG+'_AUDIT':str(int(mode=='corrupt'))},
                       text=True,capture_output=True,timeout=30)
            require(p.returncode==0 and p.stdout=='faults rejected\n','failed negative checks '+p.stderr[-300:])
        print('PASS  head error, copy and sync failures, corrupted score and token readbacks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya',type=Path)
    mode.add_argument('--audit-log',type=Path)
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--cxx',default=os.getenv('CXX','c++'))
    opt = parser.parse_args()
    if opt.audit_log:
        require(not opt.sanitize,'--sanitize needs --maya')
        with opt.audit_log.open() as stream:
            print('PASS  audited stages and useful words',*coverage(stream,int(not opt.control)))
    else:
        require(not opt.control,'--control needs --audit-log')
        simulate(opt)
