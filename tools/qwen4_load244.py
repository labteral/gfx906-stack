#!/usr/bin/env python3
"""Check packed Qwen4 wide projection reads and compare complete gfx906 objects."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode=True
from qwen4_lds243 import TOOLS, W, between, check, compile_wide, q, records, wide

PATCH=TOOLS/'qwen4-load244.patch'
TABLE=TOOLS.parent/'docs/data/qwen4-load244.csv'
SWITCH='STRATA_TEST_LOAD244'
OID='ca26b686e18f428f796686e78050648fed83da53'


def adapter(source):
    text=between(source,'struct Q81Block','// the nonlinear IQ4')
    text+=between(source,'struct Raw {','// Every decoder:')
    for prefix in ('struct DIq4xs','template <bool Q5>','struct DQ6','struct DQ8'):
        text+=between(source,prefix,'    __device__ __forceinline__ static void decode(')+'};\n'
    text+='''__attribute__((noinline))
void activation(const Q81Block* xr,int pp,int& ads,int4& a0,int4& a1) {
'''
    text+=between(source,'        const Q81Block* b = xr + 2 * pp;','    };')+'}\n'
    check(text.count('__builtin_memcpy')==26,'unexpected number of typed loads')
    return text


def host(work,sanitize):
    (work/'load.inc').write_text(adapter((work/W).read_text()))
    env={k:v for k,v in os.environ.items() if not k.startswith(('GIT_','STRATA_'))}
    args=[env.get('CLANGXX','clang++'),'-std=c++20','-I.',TOOLS/'qwen4_load244.cpp','-o','read']
    def build(flags):
        sp.run([*args,*flags],env=env,cwd=work,check=True,timeout=120)
    if sanitize:
        build(['-O1','-fsanitize=alignment','-fno-sanitize-recover=all'])
        for label in ('i','6','8','a','4','5'):
            r=sp.run(['./read',label],env=dict(env,UBSAN_OPTIONS='symbolize=0'),
                     cwd=work,capture_output=True,timeout=15)
            # Clang may preserve the lower alignment of the Q8_1 payload field.
            if label in ('4','5') or (label=='a' and r.returncode==0):
                check(r.returncode==0 and not r.stderr,'unexpected alignment control '+label)
            else:
                check(r.returncode!=0 and b'misaligned address' in r.stderr and
                      b'requires 16 byte alignment' in r.stderr and b'load.inc' in r.stderr,
                      'missing alignment control '+label)
            if label=='a':
                print('Q8_1 UBSan diagnostic:',bool(r.returncode),file=sys.stderr)
        print('PASS  original IQ4_XS, Q6_K and Q8_0 alignment faults, two aligned controls',file=sys.stderr)
        flags=['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    else:
        flags=['-O2']
    build([*flags,'-D'+SWITCH+'=1'])
    return sp.check_output(['./read'],cwd=work,env=env,timeout=30,text=True)


def validate(data):
    rows=list(csv.DictReader(io.StringIO(data)))
    check(len(rows)==24,'missing address classes')
    seen=set()
    for r in rows:
        k=r['format']
        n,o,c,b,v,f,w,g=[int(r[t]) for t in ('n_in','offsets','calls','source_bytes','vector_reads','off16',
                                            'word_reads','off4')]
        key=k,n,o
        check(key not in seen and n in (2048,8192) and o in (1,4 if k=='Q8_1' else 16),'offset coverage')
        seen.add(key)
        size,nv,nw,num,den={'IQ4_XS':(40,2,2,1,2),'Q4_K':(48,3,0,0,1),'Q5_K':(80,5,0,0,1),
                            'Q6_K':(102,6,1,7,8),'Q8_0':(68,4,0,7,8),'Q8_1':(36,2,1,3,4)}[k]
        check(c==o*n//(32 if k=='Q8_1' else 64) and (b,v,w)==(c*size,c*nv,c*nw),'byte counts')
        if o==16:
            num,den=15,16
        check(f*den==num*v and g==(w*3//4 if o==16 else w//2 if k=='Q6_K' else 0),'alignment histogram')
    return sum(int(r['calls']) for r in rows),sum(int(r['source_bytes']) for r in rows)


def ir_alignment(tmp,work,env,cc):
    # Inspect the optimized IR before target selection merges adjacent loads.
    flags,_=q.head.flags(tmp/'headers')
    flags=[f for f in flags if f not in ('-Xoffload-linker','--threads=1','--no-offload-new-driver')]
    flags+=['--cuda-device-only','-S','-emit-llvm','-gline-tables-only','-Wno-pass-failed',
            '-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    lines=(work/W).read_text().splitlines()
    first=next(i for i,l in enumerate(lines,1) if 'struct DIq4xs {' in l)
    start=next(i for i,l in enumerate(lines,1) if 'const Q81Block* b = xr' in l)
    stop=next(i for i,l in enumerate(lines,1) if 'float acc[TM][TN]' in l)
    for mode in (0,1):
        text=sp.check_output([cc,*flags,'-D'+SWITCH+'='+str(mode),W,'-o','-'],cwd=work,env=env,text=True)
        dbg={d:int(l) for d,l in re.findall(r'!(\d+) = !DILocation\(line: (\d+),',text)}
        seen=0
        for block in text.split('define ')[1:]:
            if '11tile_kernel' not in block.split('\n',1)[0]:
                continue
            seen+=1
            body=block.split('\n}',1)[0]
            reads=[(dbg[d],int(a)) for a,d in re.findall(
                r'load i32, ptr addrspace\(1\).+?align (\d+).+?!dbg !(\d+)',body) if d in dbg]
            activations=[a for l,a in reads if start<l<stop]
            weights=[a for l,a in reads if first<=l<start]
            check(activations==[4]*18 and weights and
                  (set(weights)=={1} if mode else max(weights)==16),'unexpected global address assumptions')
        check(seen==10,'missing dense specializations')
    print('PASS  weight i32 alignment up to 16 becomes 1, Q8_1 stays 4 across ten kernels')


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('strata','inputs','clang'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--csv',action='store_true')
    parser.add_argument('--sanitize',action='store_true')
    args=parser.parse_args()
    check(bool(args.strata)==bool(args.inputs)==bool(args.clang),'supply --strata, --inputs and --clang together')
    check(not (args.csv and args.strata),'use --csv with the CPU check only')
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name).resolve()
        work=tmp/'tree'
        work.mkdir()
        if args.strata:
            env=q.staged.environment(tmp,args.clang)
            env['GIT_CEILING_DIRECTORIES']=str(tmp)
            q.head.restore(args.strata.resolve(),work,env)
        apply=wide(work,PATCH,OID)
        data=host(work,args.sanitize)
        counts=validate(data)
        if args.csv:
            sys.stdout.write(data)
            return
        check(data==TABLE.read_text(),'wide address table changed')
        print('PASS  %d packed reads, %d source bytes, exact payloads and untouched fields'%counts,flush=True)
        if args.strata:
            images=compile_wide(tmp,work,env,args.clang,args.inputs.resolve(),apply,SWITCH,(1,),records)
            check(images[0]==images[1] and (tmp/'0.o').read_bytes()==(tmp/'1.o').read_bytes(),
                  'HIP host or device code changed')
            ir_alignment(tmp,work,env,args.clang)
            print('PASS  19 kernels, byte-exact HIP object, device SHA256',
                  hashlib.sha256((tmp/'1.co').read_bytes()).hexdigest())


if __name__=='__main__':
    main()
