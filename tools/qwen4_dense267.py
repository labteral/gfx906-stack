#!/usr/bin/env python3
"""Replay and cross-compile opt-in DPP folds in the four narrow Strata formats."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from qwen4_offline import adapt, CUDA
import qwen4_hcq262 as hc
from qwen4_hcq262 import HERE, check, elf, q

PATCH = HERE/'qwen4-dense267.patch'
TABLE = HERE.parent/'docs/data/qwen4-dense267.csv'
FLAG = 'STRATA_TEST_DENSE267'
DENSE = CUDA/'gfx906_narrow_dense.cuh'
PREFIX = '_ZN2nd6kernel'
SHAPE = ('format','tp','wk','pr','dp','lb')
KEYS = (*SHAPE,'host_ref','code_bytes','dot4','waits','loads16','vm_waits','vgpr_count','sgpr_count',
        'vgpr_spill_count','sgpr_spill_count','private_segment_fixed_size','group_segment_fixed_size','sha256')


def stage(work):
    return hc.overlay(work,PATCH,DENSE,'e81110e0d04f78b00ea99832b6b1db541b7bc6b0')


def replay(work,before,after,sanitize):
    adapt(work,before,'base')
    adapt(work,after,'trial')
    opts = (['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
            if sanitize else ['-O2'])
    env = {k:v for k,v in os.environ.items() if not k.startswith(('GIT_','STRATA_'))}
    exe = work/'replay'
    sp.run([env.get('CXX','clang++'),'-std=c++17',*opts,'-ffp-contract=off','-fno-fast-math',
            '-fno-strict-aliasing','-I.','-DSTRATA_HIP_GFX906=1',f'-D{FLAG}=1',
            HERE/'qwen4_narrow_check.cpp','-o',exe],check=True,cwd=work,env=env,timeout=180)
    sp.run([exe],check=True,cwd=work,env=env,timeout=240)


def metrics(tool,obj,arm,flag):
    check(flag==FLAG,'wrong dense flag')
    rows = list(q.h.inspect(tool,obj,'0066',False))
    co = obj.with_suffix('.co')
    kernels = elf.image(tool,co,False,expected=33)
    wanted = {name:q.h.shape(name) for name in kernels if name.startswith(PREFIX)}
    check(len(wanted)==30,'dense inventory')
    result = []
    for name,_,code,_,body,ops in elf.disassemble(tool,co,kernels,wanted):
        fmt,tp,wk,pr,dp,lb = wanted[name]
        r, = [v for v in rows if tuple(v[k] for k in SHAPE)==wanted[name]]
        if not r['host_ref']:
            check(fmt=='Q5_K' and (tp==1)==(pr==8),'unexpected unused specialization')
            continue
        slots = pr*tp
        expected = (slots,slots//2 if slots>=8 else 0,slots//8 if slots>=16 else 0,
                    slots//8 if slots>=16 else 0,slots//8 if slots==32 else 0)
        dpp = hc.check_dpp(body,ops,expected if arm=='trial' else (0,)*5)
        delays = [int(x)+1 for x in re.findall(r'^\s*s_nop (\d+)',body,re.M)]
        check(len(delays)==ops['s_nop'] and len(code)==r['code_bytes'],'kernel coverage')
        result.append(dict(arm=arm,**{k:r[k] for k in KEYS[:-1]},instructions=sum(ops.values()),
                           delay_slots=sum(delays),swizzles=ops['ds_swizzle_b32'],dpp_adds=dpp,
                           barriers=ops['s_barrier'],sha256=r['sha256']))
    check(len(result)==24,'dense launch references')
    return kernels, sorted(result,key=lambda r:tuple(r[k] for k in SHAPE))


def build(tmp,work,env,cc,inputs,apply):
    return hc.build(tmp,work,env,cc,inputs,apply,FLAG,inspect=metrics,prefix=PREFIX)


def load():
    with q.h.REPORT.open() as f:
        baseline = [r for r in csv.DictReader(f) if r['build']=='0066' and r['format']!='HC' and r['host_ref']=='1']
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows)==48 and len(baseline)==24,'table length')
    for ref, a, b in zip(baseline,rows[:24],rows[24:],strict=True):
        check((a['arm'],b['arm'])==('control','trial') and all(a[k]==ref[k] for k in KEYS),'baseline mismatch')
        check(all(a[k]==b[k] for k in (*SHAPE,'host_ref','dot4',*KEYS[10:-1],'barriers')),'resource drift')
        pairs = int(a['tp'])*int(a['pr'])-2
        check(a['dpp_adds']=='0' and int(b['dpp_adds'])==2*pairs and
              int(a['swizzles'])-int(b['swizzles'])==pairs,'dense reduction shape')
        check(all(0<int(b[k])<int(a[k]) for k in ('instructions','waits','code_bytes')) and
              0<=int(b['delay_slots'])<=int(a['delay_slots']) and
              re.fullmatch('[a-f0-9]{64}',b['sha256']) and a['sha256']!=b['sha256'],'dense code')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--strata',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--clang',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-table',action='store_true')
    mode.add_argument('--sanitize',action='store_true')
    opt = parser.parse_args()
    check(bool(opt.strata)==bool(opt.inputs)==bool(opt.clang),'supply --strata, --inputs and --clang together')
    expected = load()
    if opt.check_table:
        check(not opt.strata,'omit build flags for a table check')
        print('PASS  dense267 resource table and 24 pinned controls')
        sys.exit(0)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp/'source'
        work.mkdir()
        before, after, apply = stage(work)
        replay(work,before,after,opt.sanitize)
        if opt.strata:
            env = q.staged.environment(tmp,opt.clang)
            env['GIT_CEILING_DIRECTORIES'] = str(tmp)
            q.h.project_headers(work,opt.strata.resolve(),env)
            actual = build(tmp,work,env,opt.clang,opt.inputs.resolve(),apply)
            check(actual==expected,'HIP compiler records changed')
