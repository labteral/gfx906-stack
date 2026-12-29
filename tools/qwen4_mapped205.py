#!/usr/bin/env python3
"""Replay and optionally cross-compile the seven MTP input copies on pinned Qwen 4."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import qwen4_single189 as q
from qwen4_offline import CUDA, between, replace, require, run

PATCH = Path(__file__).with_suffix('.patch')
DATA = PATCH.parents[1]/'docs/data/qwen4-mapped205.csv'
API = q.h.INCLUDE/'kernels/elementwise.hpp'
SRC = CUDA/'elementwise.cu'
MTP = q.head.CORE/'mtp.cpp'
EXTRA = {SRC:'e7cc4521271e863b0a7a96a8b4caec7fa91b340e', API:'734be47143edd01a33c36c28525d3ceaf1ab56a8',
         q.h.INCLUDE/'core/geometry.hpp':'7d24bf8820e2392ef8f68191b467c075d9e731c9',
         q.h.INCLUDE/'core/geometries/q4_lite.hpp':'03506df5b9074b6ce92a14d11447fffe742495eb'}
TRIAL = '2d2e2730899411883a8298e748030070c0bd4dd4'
FLAG = 'STRATA_GFX906_MAPPED205'
DEFINE = '-DSTRATA_TEST_MAPPED205=1'


def scenarios():
    yield 'capacity,width,residual_words,control_blocks,trial_blocks,duplicate_words_removed'
    for cap in range(1,9):
        for width in range(1,cap+1):
            residual = 8192*width
            blocks = min(residual//1024,32)
            small = 4 if width==cap else 6
            yield f'{cap},{width},{residual},{7*blocks},{blocks+small},{20 if width==cap else 0}'


def check_table():
    rows = list(scenarios())
    require(DATA.read_text()=='\n'.join(rows)+'\n','launch table changed')
    # Each source/destination offset combination plus the aligned case.
    totals = [sum(int(row.split(',')[i]) for row in rows[1:])*17 for i in (3,4,5)]
    require(totals==[95200,17000,2720],'fixture aggregates')


def restore(src, work, env):
    with scoped.dict(q.head.BLOBS,EXTRA):
        q.head.restore(src,work,env)
    data = PATCH.read_bytes()
    stats = run(work,['git','apply','--no-index','--numstat','-'],data=data,stage='scope')
    require(stats.decode().strip().split()==['51','0',str(SRC)],'unexpected overlay scope')

    def apply(reverse=False):
        run(work,['git','apply','--no-index','--whitespace=error',*(['-R'] if reverse else []),'-'],
            data=data,stage='reverse' if reverse else 'apply')
        require(q.h.blob(work/SRC)==(EXTRA[SRC] if reverse else TRIAL),'unexpected HIP source')

    before = (work/SRC).read_bytes()
    apply()
    after = (work/SRC).read_text()
    apply(True)
    require(before==(work/SRC).read_bytes(),'inexact reversal')
    return before.decode(),after,apply


def extract(work,old,new):
    mtp = (work/MTP).read_text()
    start = '    const int ra = 2 * max_t_ - 1;'
    cut = '    copy_from_mapped_multi(in, 7, cs_);'
    require(mtp.count(start)==mtp.count(cut)==1 and
            'const int64_t HCN = g_->hc * g_->n_embd;' in mtp[mtp.index('bool MtpDrafter::capture_round('):mtp.index(start)]
            and cut+'\n    ok = record_front(T, 0, cs_, err);' in mtp,'caller drift')
    (work/'round.inc').write_text(between(mtp,start,cut))
    fn = q.function
    src = fn(new,'struct MappedCopies {')+';\n'
    entry = '__global__ void copy_from_mapped_multi_kernel('
    require(fn(new,entry)==fn(old,entry),'existing GPU entry changed')
    src += fn(new,entry)+'\n'+fn(new,'static int mapped205_small(')+'\n'
    src += fn(new,'__global__ void copy_mapped205_kernel(')
    # Preserve indexing, scalar/vector selection and strides. Check and copy
    # bytes in the fixture without aliasing the int32 buffers as float4.
    for ty,n,op in (('float4',4,'((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];'),
                    ('int32_t',1,'((int32_t*) c.dst)[i] = s[i];')):
        src = replace(src,f'const volatile {ty}* s = (const volatile {ty}*) c.src;','',2)
        src = replace(src,op,f'access_words(c,i,{n});',2)
    (work/'kernels.inc').write_text(src+'\n')
    def launcher(text,label):
        body = fn(text,'void copy_from_mapped_multi(')
        body = replace(body,'void copy_from_mapped_multi(','void '+label+'(')
        body = replace(body,'copy_from_mapped_multi_kernel<<<','emulate(')
        if label=='candidate':
            body = replace(body,'copy_mapped205_kernel<<<','emulate(')
        return replace(body,'>>>(a',', a',2 if label=='candidate' else 1)
    (work/'dispatch.inc').write_text(launcher(old,'original')+'\n'+launcher(new,'candidate'))


def simulate(work,sanitize):
    flags = ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-g'] if sanitize else []
    cxx = os.environ.get('CXX','clang++')
    env = {k:v for k,v in os.environ.items() if not k.startswith('STRATA_')}
    env['TMPDIR'] = str(work)
    sp.run([cxx,'-std=c++20','-O2','-UNDEBUG','-DSTRATA_VERIFY_MAX_T=64','-Igeo','-Iengine/include','-I.',
            *flags,PATCH.with_suffix('.cpp'),'-o','check'],cwd=work,env=env,check=True)
    stats = sp.check_output(['./check'],cwd=work,env=env,text=True,timeout=60)
    require(list(map(int,stats.split()))==[612,16806064,1976856,14829208,95200,17000,2720],
            'copy coverage changed')
    print('PASS  cases, words, vector, scalar, old blocks, new blocks, duplicate writes removed',stats.strip())



def build(tmp, work, env, cc, inputs, apply):
    from maya_ack177 import fetch_records

    def tool(name, *args):
        return sp.check_output([cc.with_name(name),*args],env=env,cwd=work,text=True)

    version = tool(cc.name,'--version').splitlines()[0]
    linker = sp.check_output(['ld.lld','--version'],env=env,text=True)
    require('clang version 23.1.8' in version and 'LLD 23.1.8' in linker,'expected LLVM and LLD 23.1.8')
    device,host = q.head.flags(q.hip.headers(tmp,inputs,env))
    plan = sp.run([cc,*device,'-###','-c',SRC],cwd=work,env=env,check=True,stderr=sp.PIPE,text=True).stderr
    for bc in ('ockl.bc','ocml.bc','oclc_isa_version_906.bc','oclc_wavefrontsize64_on.bc'):
        require(str(tmp/'headers'/q.hip.DEVICE/bc) in plan,'missing '+bc)
    common = ['-Wno-deprecated-declarations','-Wno-unused-value','-Wno-cuda-compat','-Wno-pass-failed',
              '-Wno-inconsistent-missing-override','-Wno-format']
    print('PASS  nine cached inputs, gfx906 wave64,',version,flush=True)
    sp.run([cc,*host,*common,'-c',MTP,'-o','mtp.o'],check=True,env=env,cwd=work)
    caller, = re.findall(r' U (\w+copy_from_mapped_multiE\w+)',tool('llvm-nm','mtp.o'))

    def objects(label):
        trial = label=='trial'
        obj = work/'unit.o'
        sp.run([cc,*device,*common,'-cuid=qwen4_mapped205',*([DEFINE] if trial else []),'-c',SRC,'-o',obj],
               check=True,env=env,cwd=work)
        raw = obj.read_bytes()
        names = tool('llvm-nm',obj)
        require('elf64-x86-64' in tool('llvm-readobj','-h',obj) and ' T '+caller+'\n' in names,'host interface')
        require(('copy_mapped205_kernel' in names)==trial and (FLAG.encode()+b'\0' in raw)==trial,'host gate')
        fat = work/'unit.fat'
        co = work/(label+'.co')
        tool('llvm-objcopy','--dump-section','.hip_fatbin='+str(fat),obj,os.devnull)
        tool('clang-offload-bundler','--type=o','--unbundle','--targets='+q.h.TARGET,
             '--input='+str(fat),'--output='+str(co))
        fat.unlink()
        require('AMDGCN_GFX906' in tool('llvm-readobj','-h',co) and not tool('llvm-nm','-u',co).strip(),
                'unresolved or wrong GPU image')
        return raw,fetch_records(tool,co),co.read_bytes()

    base,a,ca = objects('base')
    apply()
    off,a0,c0 = objects('disabled')
    require(base==off and a==a0 and ca==c0,'disabled object drift')
    on,b,_ = objects('trial')
    apply(True)
    require(base!=on and a.keys()<b.keys(),'missing trial')
    extra, = b.keys()-a.keys()
    require('copy_mapped205_kernel' in extra,'unexpected new entry')
    require(all(b[k]==v for k,v in a.items()),'another kernel changed')
    print('PASS  byte-identical disabled object and',len(a),'unchanged kernel bodies')
    original, = [name for name in a if 'copy_from_mapped_multi_kernel' in name]
    for name,size,args in ((original,408,448),(extra,444,456)):
        require(all(b[name][k]==0 for k in ('group_segment_fixed_size','private_segment_fixed_size',
                                            'sgpr_spill_count','vgpr_spill_count')),'scratch or spills')
        require((b[name]['vgpr_count'],b[name]['sgpr_count'])==(12,18),'register count')
        require((b[name]['text_bytes'],b[name]['kernarg_segment_size'])==(size,args),'code or ABI changed')
    print('original',b[original])
    print('compact',b[extra])


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--strata',type=Path)
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--clang',type=Path)
    args = parser.parse_args()
    check_table()
    if not args.strata:
        require(not (args.inputs or args.clang or args.sanitize),'provide --strata for builds')
        print('PASS  36 MTP input layouts and aggregate copy counts')
        return
    require(bool(args.inputs)==bool(args.clang),'supply both --inputs and --clang')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp/'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp,cc)
        old,new,apply = restore(args.strata.resolve(),work,env)
        print('PASS  Strata 0067 and byte-exact reversal',flush=True)
        extract(work,old,new)
        simulate(work,args.sanitize)
        if args.inputs:
            build(tmp,work,env,cc,args.inputs.resolve(),apply)


if __name__ == '__main__':
    main()
