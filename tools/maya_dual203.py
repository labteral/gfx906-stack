"""Instruction checks and host extraction for the two-head sparse attention trial."""
import re
import sys

sys.dont_write_bytecode = True
from maya_attn199 import dot
from maya_cache_replay import require


def adapt_dual(trial):
    code = trial[trial.index('static bool use_dual203'):]
    code,n = re.subn(r'__global__ void __launch_bounds__\(kThreads\)\s+sparse_attn_mh2_kernel',
                     'Lane candidate',code)
    require(n==1 and code.count('warp_sum(')==3 and code.count('warp_max(')==1,
            'paired attention signature or reduction drift')
    code = code.replace('__shared__','static').replace('#pragma unroll','')
    # Count the actual key and value loads in the extracted block. Output
    # agreement alone would not reveal extra traffic from repeated reads.
    code = code.replace('__builtin_memcpy(bits, rows[jj] + lane * 16, sizeof(bits));',
                        'read_key(bits, rows[jj] + lane * 16);')
    code,n = re.subn(r'\*\(const uint32_t\*\) \(rows\[(j(?: \+ \d)?)\] \+ c\)',
                     r'read_value(rows[\1] + c)',code)
    require(n==5 and code.count('read_key(')==1,'unexpected key or value expression')
    for v in ('s0','s1','s','m'):
        arg = f'__shfl_xor_sync(0xffffffffu, {v}, step)'
        op = 'max' if v=='m' else 'sum'
        call = f'{v} = warp_{op}({v});'
        require(code.count(call)==1,'missing reduction '+v)
        expr = f'{v} += {arg};' if op=='sum' else f'{v} = fmaxf({v},{arg});'
        code = code.replace(call,'for (int step=16; step>0; step/=2) '+expr)
    return code


def verify_dual(tool,paths,a,b):
    require(len(a)==202 and len(b)==203 and a.keys()<b.keys(),'paired attention inventory')
    name, = b.keys()-a.keys()
    require('sparse_attn_mh2_kernelILb1E' in name,'unexpected kernel')
    r = b[name]
    fields = ('text_bytes','vgpr_count','sgpr_count','group_segment_fixed_size','kernarg_segment_size',
              'private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count')
    require(tuple(r[k] for k in fields)==(6912,80,43,1048,664,0,0,0),'paired attention resource drift')
    asm = tool('llvm-objdump','-d','--disassemble-symbols='+name,paths[1])
    dot(asm,True,heads=2)
    stores = [row.partition('//')[0].strip() for row in asm.splitlines() if '_store_' in row]
    require(len(stores)==2 and all(row.startswith('global_store_dwordx2 ') for row in stores)
            and stores[0].endswith('off') and stores[1].endswith('off offset:2048'),'output layout')
    require([asm.count(op) for op in ('s_barrier','ds_bpermute_b32','s_waitcnt')]==[5,8,48],
            'paired attention synchronization changed')
    print('PASS  one pair of 16-byte reads, two ordered dot products, two output pairs',file=sys.stderr)
    return {k:b[k] for k in a}
