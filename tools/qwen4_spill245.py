#!/usr/bin/env python3
"""Check a single scheduling constraint in the two spilling wide gfx906 projections."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode=True
from qwen4_lds243 import TOOLS, W, check, compile_wide, q, records, table as existing, wide, wide_ir

PATCH=TOOLS/'qwen4-spill245.patch'
TABLE=TOOLS.parent/'docs/data/qwen4-spill245.csv'
SWITCH='STRATA_TEST_SPILL245'
OID='bcd24c83fa4941934318e4083e6e8693e52ba4d6'
TARGETS={'Q5_K':'3DKqILb1EEELi4E','Q8_0':'3DQ8ELi4E'}
FIELDS=('kernel','mode','text_bytes','vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size',
        'vgpr_spill_count','sgpr_spill_count','scratch_store','scratch_load','waits','dots','workgroup_barriers',
        'global_loads','global_stores','sha256')
MARK='  tail call void @llvm.amdgcn.sched.barrier(i32 0)'


def same_ir(original,trial):
    # With the pinned compiler a single straight-line region changes order.
    # Match each SSA definition to one already seen in the original. Only
    # nonvolatile LDS reads, their addresses and one conversion may move.
    lines=trial.splitlines()
    check(lines.count(MARK)==1 and MARK not in original,'scheduling directive count')
    lines.remove(MARK)
    ref=original.splitlines()
    check(len(ref)==len(lines),'IR length changed')
    start=next(i for i,(a,b) in enumerate(zip(ref,lines)) if a!=b)
    end=next(i for i in range(start,len(ref)) if ' = fmul ' in ref[i])
    check(end-start in (25,26),'unexpected instruction window')
    def definition(line):
        m=re.fullmatch(r'  (%\d+) = (.+)',line)
        check(m,'control flow or side effect in reordered range')
        rhs=m[2]
        check((rhs.startswith(('getelementptr ','load float, ptr ')) and 'addrspace(3)' in rhs)
              or rhs.startswith('sitofp '),'unexpected operation in reordered range')
        return m[1],rhs
    previous={rhs:key for key,rhs in map(definition,ref[start:end])}
    check(len(previous)==end-start and sum(x.startswith('load ') for x in previous)==12,'LDS operands')
    rename={}
    def translate(s):
        return re.sub(r'%\d+',lambda m:rename.get(m[0],m[0]),s)
    for key,rhs in map(definition,lines[start:end]):
        canonical=translate(rhs)
        check(canonical in previous and key not in rename,'address or value changed')
        rename[key]=previous.pop(canonical)
    check(not previous and set(rename)==set(rename.values()),'SSA permutation')
    check(ref[end:]==[translate(s) for s in lines[end:]],'arithmetic, ordering or output changed')


def verify_ir(modules):
    for name,tag in TARGETS.items():
        def body(text):
            block,=[b for b in text.split('define ') if tag in b.split('\n',1)[0]]
            return block.split('\n}',1)[0]
        a,b=map(body,modules)
        same_ir(a,b)
        # Negative controls for an arithmetic edit and a changed load address.
        corrupted=re.sub(r'(load float, ptr addrspace\(3\) )%\d+',r'\g<1>%999999',b,count=1)
        for bad in (b.replace(' = fmul ',' = fadd ',1),corrupted):
            try:
                same_ir(a,bad)
            except RuntimeError:
                continue
            raise RuntimeError('missed IR negative control')
        print('PASS ',name,'unchanged optimized computations, two rejected IR edits')


def inspect(tool,co):
    symbols,rows=records(tool,co)
    asm=tool('llvm-objdump','--mcpu=gfx906','-d',co)
    for k,tag in TARGETS.items():
        symbol,=[s for s in symbols if tag in s]
        body=asm.split('<'+symbol+'>:',1)[1].split('\n\n')[0]
        ops=Counter(re.findall(r'^\s*([a-z]\w+)\s',body,re.M))
        def count(prefix):
            return sum(n for op,n in ops.items() if op.startswith(prefix))
        check(count('buffer_')==ops['buffer_store_dword']+ops['buffer_load_dword'],'unexpected buffer instruction')
        rows[k,4].update(scratch_store=ops['buffer_store_dword'],scratch_load=ops['buffer_load_dword'],
                         waits=ops['s_waitcnt'],dots=ops['v_dot4_i32_i8'],workgroup_barriers=ops['s_barrier'],
                         global_loads=count('global_load'),global_stores=count('global_store'))
    return symbols,rows


def collect(images):
    base,control=images[0]
    trial,active=images[1]
    check(base.keys()==trial.keys() and sum(r!=trial[k] for k,r in base.items())==2 and
          {key for key,r in control.items() if r!=active[key]}=={(k,4) for k in TARGETS},'wrong scope')
    return [{f:str(row[f]) for f in FIELDS} for k in TARGETS for mode in (0,1)
            for row in [dict(images[mode][1][k,4],kernel=k,mode=mode)]]


def table():
    with TABLE.open(newline='') as stream:
        reader=csv.DictReader(stream)
        check(tuple(reader.fieldnames)==FIELDS,'table columns changed')
        rows=list(reader)
    check([(r['kernel'],r['mode']) for r in rows]==[(k,m) for k in TARGETS for m in ('0','1')],'table order')
    ref={r['kernel']:r for r in existing() if r['tn']=='4' and r['mode']=='0'}
    for control,trial in zip(rows[::2],rows[1::2]):
        k=control['kernel']
        check(all(ref[k][f]==v for f,v in control.items() if f in ref[k]),'baseline mismatch')
        check(all(control[f]==trial[f] for f in ('dots','global_loads','global_stores','group_segment_fixed_size'))
              and trial['workgroup_barriers']==control['workgroup_barriers']=='2','kernel work changed')
        check(control['scratch_store']==control['scratch_load']==control['vgpr_spill_count'] and
              all(trial[f]=='0' for f in FIELDS[6:11]),'unexpected private storage')
        check(all(int(trial[f])<int(control[f]) for f in ('vgpr_count','text_bytes','waits')) and
              re.fullmatch('[a-f0-9]{64}',trial['sha256']) and trial['sha256']!=control['sha256'],'compiler counts')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('strata','inputs','clang'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--csv',action='store_true')
    args=parser.parse_args()
    check(bool(args.strata)==bool(args.inputs)==bool(args.clang),'supply --strata, --inputs and --clang together')
    check(not args.csv or args.strata,'CSV generation requires the HIP build')
    with tempfile.TemporaryDirectory() as name, redirect_stdout(sys.stderr if args.csv else sys.stdout):
        tmp=Path(name).resolve()
        work=tmp/'tree'
        work.mkdir()
        if args.strata:
            env=q.staged.environment(tmp,args.clang)
            env['GIT_CEILING_DIRECTORIES']=str(tmp)
            q.head.restore(args.strata.resolve(),work,env)
        apply=wide(work,PATCH,OID)
        check((work/W).read_text().count('__builtin_amdgcn_sched_barrier(0)')==1,'wrong constraint count')
        if not args.strata:
            table()
            print('PASS  scheduling patch reversal, original and trial resource tables')
            return
        actual=collect(compile_wide(tmp,work,env,args.clang,args.inputs.resolve(),apply,SWITCH,(1,),inspect))
        verify_ir([wide_ir(tmp,work,env,args.clang,SWITCH,i) for i in (0,1)])
        if not args.csv:
            check(actual==table(),'HIP build changed')
            print('PASS  two updated kernels, 17 unchanged')
    if args.csv:
        writer=csv.DictWriter(sys.stdout,FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(actual)


if __name__=='__main__':
    main()
