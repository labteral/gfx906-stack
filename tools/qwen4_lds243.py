#!/usr/bin/env python3
"""Check the Qwen4 wide-window quarter exchange, with optional offline HIP builds."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from qwen4_fc210 import between, check, fn, q
from qwen4_offline import run, SERIES, TOOLS

W = q.head.WIDE
PATCH = TOOLS/'qwen4-lds243.patch'
DATA = TOOLS.parent/'docs/data/qwen4-lds243.csv'
SWITCH = 'STRATA_TEST_LDS243'
FIELDS = ('kernel','tn','mode','text_bytes','vgpr_count','sgpr_count','group_segment_fixed_size',
          'private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','read_sites','write_sites',
          'read_bytes_per_lane','write_bytes_per_lane','sha256')
SYMBOLS = {'hc_up_kernel':'HC-up', 'hc_down_kernel':'HC-down', 'bf16_tile_kernel':'BF16',
           '3DKqILb0':'Q4_K', '3DKqILb1':'Q5_K', '3DQ8E':'Q8_0', '3DQ6E':'Q6_K', '6DIq4xsE':'IQ4_XS'}


def restore_wide(work):
    # File added in 0046. The ordinary CPU checks use only the public patch series.
    if not (work/W).exists():
        for number in (46,47,48):
            p, = SERIES.glob(f'{number:04d}-*.patch')
            run(work,['git','apply','--no-index','--include='+str(W),'-'],data=p.read_bytes(),stage=p.name)
    check(q.h.blob(work/W)==q.head.BLOBS[W],'unexpected wide source')


def wide(work, patch, oid):
    restore_wide(work)
    data = patch.read_bytes()
    stats = run(work,['git','apply','--no-index','--numstat','-'],data=data,stage='scope')
    check([Path(s.split('\t')[-1]) for s in stats.decode().splitlines()]==[W],'unexpected patch scope')
    def apply(reverse=False):
        run(work,['git','apply','--no-index','--whitespace=error-all',*(['-R'] if reverse else []),'-'],
            data=data,stage=patch.name)
        check(q.h.blob(work/W)==(q.head.BLOBS[W] if reverse else oid),'unexpected wide patch result')
    apply()
    apply(True)
    apply()
    return apply


def adapter(source, combined=False):
    # Copy the actual two reductions, their union layouts and the dense masked stores.
    # Only the preceding matrix products are replaced with controlled partials.
    types = between(source,'#if defined(STRATA_TEST_WIDE252)','constexpr int Q8K') if combined else ''
    types += between(source,'#if defined(STRATA_TEST_LDS243) && (','__device__ __forceinline__ void wave_fence')
    types += between(source,'#if STRATA_TEST_LDS243 == 1'+(' || STRATA_TEST_WIDE252 >= 3' if combined else '')+
                     '\ntemplate <int TN> struct HcLds',
                     'template <int TN, class RowW>')
    hc = fn(source,'template <int TN>\n__device__ __forceinline__ void hc_quarters')
    tile = fn(source,'__global__ void tile_kernel(')
    tail = tile[tile.index('#if STRATA_TEST_LDS243 == 2'):]
    dense = '''template<class D,int TN>
void dense(Lds<D,TN>& ls, float (&acc)[8][TN], float* y, int n_out, int ncols, int row0, int c0) {
    constexpr int TM = 8;
    '''+between(tile,'const int tid =','auto& s =')+tail
    return (types+hc+'\n'+dense+'\n').replace('__device__ __forceinline__ ','')


def replay(work, sanitize, *, combined=False):
    (work/'active.inc').write_text(adapter((work/W).read_text(),combined))
    env = {k:v for k,v in os.environ.items() if not k.startswith(('GIT_','STRATA_'))}
    args = ['-std=c++20','-fno-strict-aliasing','-fno-fast-math','-ffp-contract=off','-I.']
    if sanitize:
        args += ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    else:
        args += ['-O2']
    exe = work/'replay'
    switch = 'STRATA_TEST_WIDE252' if combined else SWITCH
    for mode in range(5 if combined else 3):
        sp.run([env.get('CLANGXX','clang++'),*args,'-D'+switch+'='+str(mode),TOOLS/'qwen4_lds243.cpp',
                '-o',exe],check=True,cwd=work,env=env,timeout=180)
        sp.run([exe],check=True,cwd=work,env=env,timeout=180)


def selected(kernel,tn):
    if kernel in ('HC-up','HC-down','BF16'):
        return 1
    return 0 if tn==4 and kernel in ('Q5_K','Q8_0') else 2


def records(tool, co):
    from maya_ack177 import fetch_records
    check('AMDGCN_GFX906' in tool('llvm-readobj','-h',co) and not tool('llvm-nm','-u',co).strip(),
          'wrong GPU target or unresolved device symbols')
    asm = tool('llvm-objdump','--mcpu=gfx906','-d',co)
    symbols = fetch_records(tool,co)
    check(len(symbols)==19,'wide kernel count changed')
    rows = {}
    for symbol,r in symbols.items():
        labels = [v for k,v in SYMBOLS.items() if k in symbol]
        if not labels:
            check(any(x in symbol for x in ('hc_norm_kernel','hc_down_sum_kernel','router_sum_kernel')),
                  'unknown launch')
            continue
        label, = labels
        tn = int(re.search(r'Li([24])E',symbol)[1])
        block = asm.split('<'+symbol+'>:',1)[1].split('\n\n')[0]
        check(block.count('s_barrier')==2,'unexpected workgroup barriers')
        tail = block.split('s_barrier',1)[1]
        for op in ('read','write'):
            widths = []
            for name in re.findall(r'\bds_'+op+r'\w+',tail):
                m = re.fullmatch('ds_'+op+r'(2(?:st64)?)?_b(32|64|128)',name)
                check(m,'unexpected LDS opcode '+name)
                widths.append((2 if m[1] else 1)*int(m[2])//8)
            r[op+'_sites'] = len(widths)
            r[op+'_bytes_per_lane'] = sum(widths)
        rows[label,tn] = r
    check(len(rows)==16,'quarter exchange count')
    return symbols,rows


def wide_ir(tmp,work,env,cc,switch,mode,lines=False):
    flags,_=q.head.flags(tmp/'headers')
    flags=[f for f in flags if f not in ('-Xoffload-linker','--threads=1','--no-offload-new-driver')]
    flags+=['--cuda-device-only','-S','-emit-llvm','-Wno-pass-failed',
            '-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    if lines:
        flags.append('-gline-tables-only')
    return sp.check_output([cc,*flags,'-D'+switch+'='+str(mode),W,'-o','-'],cwd=work,env=env,text=True)


def compile_wide(tmp, work, env, cc, inputs, apply, switch, modes, inspect, *, explicit_control=False):
    def tool(name,*args):
        return sp.check_output([cc.with_name(name),*args],cwd=work,env=env,text=True)
    check('clang version 23.1.8' in tool(cc.name,'--version') and
          'LLD 23.1.8' in sp.check_output(['ld.lld','--version'],env=env,text=True),'LLVM version')
    flags,_ = q.head.flags(q.hip.headers(tmp,inputs,env))
    flags += ['-Wno-pass-failed','-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    out = {}
    apply(True)
    for mode in (0,None,*modes):
        if mode is None:
            apply()
        obj = tmp/(str(mode)+'.o')
        defines = ['-D'+switch+'='+str(mode)] if mode else []
        sp.run([cc,*flags,*defines,'-cuid=wide','-c',W,'-o',obj],check=True,cwd=work,env=env)
        if mode is None:
            check(obj.read_bytes()==(tmp/'0.o').read_bytes(),'compiled-out HIP object changed')
            if explicit_control:
                ctrl = tmp/'explicit.o'
                sp.run([cc,*flags,'-D'+switch+'=0','-cuid=wide','-c',W,'-o',ctrl],check=True,cwd=work,env=env)
                check(ctrl.read_bytes()==obj.read_bytes(),'explicit control changed host or device code')
            print('PASS  compiled out, byte-exact HIP object',flush=True)
            continue
        fat,co = tmp/'unit.fat',obj.with_suffix('.co')
        tool('llvm-objcopy','--dump-section','.hip_fatbin='+str(fat),obj,os.devnull)
        tool('clang-offload-bundler','--type=o','--unbundle','--targets='+q.h.TARGET,
             '--input='+str(fat),'--output='+str(co))
        fat.unlink()
        out[mode] = inspect(tool,co)
    return out


def evaluate(images):
    base,original = images[0]
    for mode,n in ((1,6),(2,8)):
        symbols,rows = images[mode]
        changed = {k for k in rows if original[k]!=rows[k]}
        check(changed=={k for k in original if selected(*k)==mode} and len(changed)==n,
              'wrong specialization changed')
        check(base.keys()==symbols.keys() and sum(base[k]!=v for k,v in symbols.items())==n,
              'unrelated kernel changed')
    return [{f:str(row[f]) for f in FIELDS} for (kernel,tn) in sorted(original)
            for mode in sorted({0,selected(kernel,tn)})
            for row in [dict(images[mode][1][kernel,tn],kernel=kernel,tn=tn,mode=mode)]]


def table():
    with DATA.open(newline='') as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames)==FIELDS,'table columns changed')
        rows = list(reader)
    keys = [(k,t,m) for k in sorted(SYMBOLS.values()) for t in (2,4) for m in sorted({0,selected(k,t)})]
    check([(r['kernel'],int(r['tn']),int(r['mode'])) for r in rows]==keys,'missing or duplicate launches')
    for (k,t,m),row in zip(keys,rows):
        check(re.fullmatch('[a-f0-9]{64}',row['sha256']),'kernel digest')
        check(int(row['read_bytes_per_lane'])==96*t and int(row['write_bytes_per_lane'])==32*t and
              int(row['write_sites'])==2*t,'quarter traffic changed')
        if not m:
            control = row
            check(int(row['read_sites'])==(27 if (k,t)==('BF16',2) else 12*t),'control LDS read count')
            continue
        check(all(int(row[f])==int(control[f])==0 for f in FIELDS[7:10]),'private storage or spills')
        check(row['group_segment_fixed_size']==control['group_segment_fixed_size'] and
              int(row['read_sites'])==6*t and int(row['text_bytes'])<int(control['text_bytes']) and
              row['sha256']!=control['sha256'],'unexpected code or shared storage')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('strata','inputs','clang'):
        parser.add_argument('--'+name,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sanitize',action='store_true')
    mode.add_argument('--check-table',action='store_true')
    mode.add_argument('--csv',action='store_true',help='write regenerated CSV to stdout, requires HIP build')
    args = parser.parse_args()
    check(bool(args.strata)==bool(args.inputs)==bool(args.clang),'supply --strata, --inputs and --clang together')
    check(not args.csv or args.strata,'CSV generation requires the build')
    if args.check_table:
        check(not args.strata,'omit build flags for the table check')
        table()
        return
    from contextlib import redirect_stdout
    with tempfile.TemporaryDirectory() as name, redirect_stdout(sys.stderr if args.csv else sys.stdout):
        tmp = Path(name).resolve()
        work = tmp/'tree'
        work.mkdir()
        if args.strata:
            env=q.staged.environment(tmp,args.clang)
            env['GIT_CEILING_DIRECTORIES']=str(tmp)
            q.head.restore(args.strata.resolve(),work,env)
        apply = wide(work,PATCH,'c232a9672d11c78106aa7d6aa641110c2a791548')
        replay(work,args.sanitize)
        if args.strata:
            actual = evaluate(compile_wide(tmp,work,env,args.clang,args.inputs.resolve(),apply,SWITCH,(1,2),records))
            if not args.csv:
                check(actual==table(),'HIP compiler records changed')
                print('PASS  6 BF16 and 8 quantized kernels, 19 launches per image')
    if args.csv:
        writer=csv.DictWriter(sys.stdout,FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(actual)


if __name__=='__main__':
    main()
