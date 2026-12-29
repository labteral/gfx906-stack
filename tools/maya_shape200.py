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
# Text bytes, vector and scalar registers, fixed LDS and argument bytes.
RESOURCES = ((13720,101,63,912,936),(8688,53,47,784,680),(6392,53,48,784,680))


def verify_shape(tool,paths,a,b,hot=False):
    # The additional template argument is false in the three fallback symbols.
    require(len(a)==202 and len(b)==203,'kernel count')
    trial, = [name for name in b if 'sparse_attn_kernelILb1ELi0ELb1ELb1E' in name]
    control, = [name for name in a if 'sparse_attn_kernelILb1ELi0ELb1E' in name]
    before,after = a[control],b[trial]
    others = {re.sub(r'(sparse_attn_kernelILb\dELi0ELb\dE)Lb0E',r'\1',k):v for k,v in b.items() if k!=trial}
    require(others.keys()==a.keys() and all(others[k]==v for k,v in a.items() if 'sparse_attn_kernel' in k),
            'generic attention changed')
    resources = RESOURCES[2 if hot else 1]
    for path,symbol,r,expected in zip(paths,(control,trial),(before,after),
                                      (RESOURCES[0],resources),strict=True):
        require(tuple(r[k] for k in ('text_bytes','vgpr_count','sgpr_count',
                    'group_segment_fixed_size','kernarg_segment_size'))==expected,'shape resource drift')
        require(not any(r[k] for k in ('private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count')),
                'output transform spilled')
        asm = tool('llvm-objdump','-d','--disassemble-symbols='+symbol,path)
        dot(asm,False)
        if symbol==trial:
            stores = re.findall(r'\b(?:global|flat)_store_\w+',asm)
            pair = ['global_store_dwordx2']
            require(stores==(pair if hot else pair+['global_store_dword']*2),'output stores changed')
            counts = tuple(asm.count(op) for op in ('s_barrier','ds_bpermute_b32','s_waitcnt'))
            require(counts==((5,4,44) if hot else (6,12,58)), 'output collective counts changed')
        print(path.name, 'bytes, VGPR, SGPR, LDS, arguments', *expected, file=sys.stderr)
    return others


def adapt(src,name,finish):
    # Inline the pinned finish into the block scheduler so its lane exchanges
    # yield to the same simulated wave as the dot product and softmax.
    src = src.replace('__global__ void __launch_bounds__(kThreads) sparse_attn_kernel','Lane '+name)
    src = src.replace('__shared__','static').replace('#pragma unroll','').replace('return;', 'co_return;')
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


def simulate(tmp,maya,sanitize,hot=False,dual=False):
    src = tmp/SOURCE
    src.parent.mkdir(parents=True)
    before = blob(maya,SOURCE)
    src.write_bytes(before)
    apply = ['git','apply','--no-index','--whitespace=error-all']
    patches = [PATCH, TOOLS/'maya-hot202.patch'] if hot else [PATCH]
    if dual:
        patches = [TOOLS/'maya-dual203.patch']
    for patch in patches:
        sp.run([*apply,patch],cwd=tmp,check=True)
    after = src.read_text()
    for patch in reversed(patches):
        sp.run([*apply,'--reverse',patch],cwd=tmp,check=True)
    require(before==src.read_bytes(),'failed reversal')
    base = before.decode()
    hdr = blob(maya,SOURCE+'h').decode()
    numeric = blob(maya,'src/ds4/ds4_numerics.cuh').decode()
    cxx = shlex.split(os.environ.get('CXX','clang++'))
    def section(code,flags):
        start = code.index('// vector (fin)\n')+len('// vector (fin)\n')
        end = code.index('// Clean-room shared-KV',start)
        if dual:
            end = code.index('// ----',end)
        launch = function(code,'void sparse_attn(')
        return sp.check_output([*cxx,'-std=c++20','-E','-P','-x','c++',*flags,'-'],
                         input=code[start:end]+'\n'+launch,cwd=tmp,text=True)
    hip,wave,arch = '-DMAYA_USE_HIP=1','-DMAYA_HIP_WAVE64=1','-DMAYA_HIP_ARCHS=architecture'
    switch = 'DS4_TEST_HOT202' if hot else SWITCH
    if dual:
        switch = 'DS4_TEST_DUAL203'
    on = '-D'+switch+'=1'
    for flags in ([hip,wave,arch],[hip,wave,arch,'-D'+switch+'=0'],[hip,arch,on],[hip,wave,on],[wave,arch,on]):
        require(section(base,flags)==section(after,flags),'disabled attention changed')
    control = section(base,[hip,wave,arch]).split('void sparse_attn(')[0]
    trial,dispatch = section(after,[hip,wave,arch,on]).split('void sparse_attn(')
    guard = 'if (use_dual203' if dual else 'if (use_shape200'
    launch = ('sparse_attn_mh2_kernel<true>, dim3(heads / 2, T)' if dual else
              'sparse_attn_kernel<true, 0, true, true>')
    require(dispatch.index('unpack_sel_kernel') < dispatch.index(guard) < dispatch.index(launch) <
            dispatch.index('sparse_attn_kernel<true, 0, true>') and
            'if (fin_done != nullptr) *fin_done = true;' in dispatch.split(guard)[1].split('return;')[0],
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
    if dual:
        from maya_dual203 import adapt_dual
        control = function(control,'template <bool kContig, int kPre = 0, bool kFin = false>')
        require(trial.startswith(control),'single-head fallback changed')
        candidate = adapt_dual(trial)
    else:
        candidate = adapt(trial,'candidate',finish)
    code = adapt(control,'original',finish)+'\n'+candidate+'\n'
    if hot:
        # Exercise the actual final expressions with adversarial inputs that
        # would be difficult to arrange through the preceding softmax.
        original = finish.replace(dev+'void finish_vec','Lane original_finish').replace('#pragma unroll','')
        body = trial[trial.index('if constexpr (kShape200)',trial.index('float* ov =')):]
        body = body[:body.index('ov[c] = o0 / den;')]
        require(body.count('return;')==1 and 'pair202' in body,'unexpected register finish')
        code += '\ntemplate<bool kPack>\n'+original+'\n'
        code += '''Lane pair_finish(float* ov, const float* src, const Finish& fin, int t, float den) {
            const int c = 2*threadIdx.x, d = 512;
            const float o0 = src[c], o1 = src[c+1];
        '''+body[body.index('{'):].replace('return;', 'co_return;')+'\n}\n'
    (tmp/'kernels.inc').write_text(code)
    flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
             '-fno-omit-frame-pointer'] if sanitize else ['-O2']
    sp.run([*cxx,'-std=c++20','-fno-strict-aliasing','-fno-fast-math','-ffp-contract=off',
            *flags,'-DTEST_HOT='+str(int(hot)),'-DTEST_DUAL='+str(int(dual)),
            '-I',tmp,TOOLS/'maya_shape200.cpp','-o',tmp/'check'],cwd=tmp,check=True)
    sp.run([tmp/'check'],cwd=tmp,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--sanitize',action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--hot',action='store_true',help='check the two-value register finish')
    group.add_argument('--dual',action='store_true',help='compare two heads against independent blocks')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        simulate(Path(folder),args.maya,args.sanitize,args.hot,args.dual)


if __name__ == '__main__':
    main()
