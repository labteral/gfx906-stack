#!/usr/bin/env python3
"""Check the shape-specialized sparse attention finish on the pinned Maya source."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import blob
from maya_attn199 import dot
from maya_cache_replay import require
from maya_cpu_offline import TOOLS
from maya_route190 import SOURCE, function

PATCH = TOOLS/'maya-shape200.patch'
SWITCH = 'DS4_TEST_SHAPE200'


def verify_shape(tool,paths,a,b):
    # The additional template argument is false in the three fallback symbols.
    require(len(a)==202 and len(b)==203,'kernel count')
    trial, = [name for name in b if 'sparse_attn_kernelILb1ELi0ELb1ELb1E' in name]
    control, = [name for name in a if 'sparse_attn_kernelILb1ELi0ELb1E' in name]
    before,after = a[control],b[trial]
    others = {re.sub(r'(sparse_attn_kernelILb\dELi0ELb\dE)Lb0E',r'\1',k):v for k,v in b.items() if k!=trial}
    require(others.keys()==a.keys() and all(others[k]==v for k,v in a.items() if 'sparse_attn_kernel' in k),
            'generic attention changed')
    for path,symbol,r,expected in zip(paths,(control,trial),(before,after),
                                      ((13720,101,63,912,936),(8688,53,47,784,680)),strict=True):
        require(tuple(r[k] for k in ('text_bytes','vgpr_count','sgpr_count',
                    'group_segment_fixed_size','kernarg_segment_size'))==expected,'shape resource drift')
        require(not any(r[k] for k in ('private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count')),
                'output transform spilled')
        asm = tool('llvm-objdump','-d','--disassemble-symbols='+symbol,path)
        dot(asm,False)
        print(path.name, 'bytes, VGPR, SGPR, LDS, arguments', *expected, file=sys.stderr)
    return others


def adapt(src,name,finish):
    # Inline the pinned finish into the block scheduler so its lane exchanges
    # yield to the same simulated wave as the dot product and softmax.
    src = src.replace('__global__ void __launch_bounds__(kThreads) sparse_attn_kernel','Lane '+name)
    src = src.replace('__shared__','static').replace('#pragma unroll','')
    for var,kind in (('s','sum'),('m','max')):
        call = f'{var} = warp_{kind}({var});'
        require(src.count(call)==(3 if kind=='sum' else 1),'unexpected reduction sites')
        other = f'__shfl_xor_sync(0xffffffffu, {var}, step)'
        update = f'{var} += {other};' if kind=='sum' else f'{var} = fmaxf({var},{other});'
        src = src.replace(call,'for (int step=16; step>0; step/=2) '+update)
    call = re.search(r'finish_vec<false>\(ov, d, fin, (.+?),\s+(.+?), v\);',src)
    require(call is not None,'missing fused transform')
    body = finish[finish.index('{')+1:finish.rindex('}')].replace('#pragma unroll','')
    args = f"""const int pos = {call[1]};
        uint16_t* target = {call[2]};
        const long long vi = v;
        const int len = d;
        const Finish& f = fin;
        constexpr bool kPack = false;
        {{ uint16_t* d = target; float* v = ov;
        {body}
        }}"""
    return src[:call.start()]+args+src[call.end():]


def simulate(tmp,maya,sanitize):
    src = tmp/SOURCE
    src.parent.mkdir(parents=True)
    before = blob(maya,SOURCE)
    src.write_bytes(before)
    apply = ['git','apply','--no-index','--whitespace=error-all']
    sp.run([*apply,PATCH],cwd=tmp,check=True)
    after = src.read_text()
    sp.run([*apply,'--reverse',PATCH],cwd=tmp,check=True)
    require(before==src.read_bytes(),'failed reversal')
    base = before.decode()
    hdr = blob(maya,SOURCE+'h').decode()
    numeric = blob(maya,'src/ds4/ds4_numerics.cuh').decode()
    cxx = shlex.split(os.environ.get('CXX','clang++'))
    def section(code,flags):
        start = code.index('// vector (fin)\n')+len('// vector (fin)\n')
        end = code.index('// Clean-room shared-KV',start)
        launch = function(code,'void sparse_attn(')
        return sp.check_output([*cxx,'-std=c++20','-E','-P','-x','c++',*flags,'-'],
                         input=code[start:end]+'\n'+launch,cwd=tmp,text=True)
    hip,wave,arch = '-DMAYA_USE_HIP=1','-DMAYA_HIP_WAVE64=1','-DMAYA_HIP_ARCHS=architecture'
    on = '-D'+SWITCH+'=1'
    for flags in ([hip,wave,arch],[hip,wave,arch,'-D'+SWITCH+'=0'],[hip,arch,on],[hip,wave,on],[wave,arch,on]):
        require(section(base,flags)==section(after,flags),'disabled attention changed')
    control = section(base,[hip,wave,arch]).split('void sparse_attn(')[0]
    trial,dispatch = section(after,[hip,wave,arch,on]).split('void sparse_attn(')
    require(dispatch.index('unpack_sel_kernel') < dispatch.index('if (use_shape200') <
            dispatch.index('sparse_attn_kernel<true, 0, true, true>') <
            dispatch.index('sparse_attn_kernel<true, 0, true>') and
            'if (fin_done != nullptr) *fin_done = true;' in dispatch.split('if (use_shape200')[1].split('return;')[0],
            'launch or finish flag drift')
    constants = [re.search(r'^constexpr int '+k+r' = \d+;',code,re.M)[0]
                 for code,keys in ((hdr,('kWin','kAttnScratchT')),(base,('kAttTile','kThreads','kFinMax')))
                 for k in keys]
    structs = [function(hdr,'struct '+k+' {')+';' for k in ('Finish','AttnRows')]
    dev = '__device__ __forceinline__ '
    helpers = [function(code,dev+'float '+k+'(').replace(dev,'static ')
               for code,k in ((numeric,'e4m3_round'),(base,'pow2_ceil'))]
    finish = function(base,dev+'void finish_vec(')
    (tmp/'types.inc').write_text('\n'.join(constants+structs+helpers)+'\n')
    (tmp/'kernels.inc').write_text(adapt(control,'original',finish)+'\n'+adapt(trial,'candidate',finish)+'\n')
    flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
             '-fno-omit-frame-pointer'] if sanitize else ['-O2']
    sp.run([*cxx,'-std=c++20','-fno-strict-aliasing','-fno-fast-math','-ffp-contract=off',
            *flags,'-I',tmp,TOOLS/'maya_shape200.cpp','-o',tmp/'check'],cwd=tmp,check=True)
    sp.run([tmp/'check'],cwd=tmp,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--sanitize',action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        simulate(Path(folder),args.maya,args.sanitize)


if __name__ == '__main__':
    main()
