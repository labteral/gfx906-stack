#!/usr/bin/env python3
"""Replay and cross-compile the optional Q8_1 stores in Strata's narrow HC reader."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_perm255 as elf
from qwen4_hc235 import adapter, check, q, HERE, HC, SOURCE
from qwen4_offline import run, snapshot

PATCH = HERE / 'qwen4-hcq262.patch'
TABLE = HERE.parent / 'docs/data/qwen4-hcq262.csv'
FLAG = 'STRATA_TEST_HCQ262'
KEYS = ('code_bytes', 'waits', 'loads16', 'vgpr_count', 'sgpr_count',
        'group_segment_fixed_size', 'private_segment_fixed_size', 'vgpr_spill_count',
        'sgpr_spill_count', 'sha256')


def stage(work):
    q.h.restore(work)
    before = snapshot(work)
    data = PATCH.read_bytes()
    stats = run(work, ['git','apply','--no-index','--numstat','-'], data=data, stage='HC scope')
    check([Path(s.split('\t')[-1]) for s in stats.decode().splitlines()] == [HC], 'unexpected patch scope')

    def apply(reverse=False):
        run(work, ['git','apply','--no-index','--whitespace=error-all',*(['-R'] if reverse else []),'-'],
            data=data, stage='HCQ262 overlay')
    apply()
    after = snapshot(work)
    check(q.h.blob(work/HC) == '17dd7ddafaacdcdf7702dea30e882575c7005f55', 'changed HC source')
    apply(True)
    check(snapshot(work) == before, 'failed reversal')
    return before, after, apply


def replay(work, before, after, sanitize):
    args = ['-std=c++20','-fno-strict-aliasing','-fno-fast-math','-ffp-contract=off','-I.',
            '-DSTRATA_HIP_GFX906=1']
    if sanitize:
        args += ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    else:
        args += ['-O2']
    env = {k:v for k,v in os.environ.items() if not k.startswith(('GIT_','STRATA_'))}
    blobs = []
    for trial, source in enumerate((before, after)):
        (work/'active.inc').write_text(adapter(source, three=False))
        exe = work/'replay'
        sp.run([env.get('CXX','clang++'), *args, f'-D{FLAG}={trial}', HERE/'qwen4_hcq262.cpp', '-o',exe],
               cwd=work, env=env, check=True, timeout=180)
        result = sp.run([exe], cwd=work, env=env, capture_output=True, timeout=180)
        check(result.returncode == 0, 'simulation failed: '+result.stderr.decode(errors='replace')[:400])
        if trial:
            check(re.fullmatch(rb'hcq262 rejected [1-9]\d* incorrect headers\n',result.stderr), 'missing mutation')
            print(result.stderr.decode().strip())
        else:
            check(not result.stderr, 'unexpected reference diagnostic')
        blobs.append(result.stdout)
    # R with its stride, low rank, scales, injection, mixed, Q8, partials and guards.
    words = sum(t*(8192+16*(flags&1)+256+4+4+2048+64*9) + 64*80 + 6*8
                for t in range(1,5) for flags in range(8))
    check(len(blobs[0]) == words*4 and blobs[0] == blobs[1], 'different HC outputs')
    print(f'PASS  hcq262 32 windows, 2560 Q8 blocks, {words*4} identical bytes including guards')


def metrics(tool, obj, arm):
    rows = list(q.h.inspect(tool, obj, '0066', False))
    co = obj.with_suffix('.co')
    kernels = elf.image(tool, co, False, expected=33)
    wanted = {name:q.h.shape(name)[1] for name in kernels if name.startswith('_ZN3nhc11read_kernel')}
    check(sorted(wanted.values()) == [1,2,4], 'wrong HC kernels')
    records = []
    for name, pc, code, fields, body, ops in elf.disassemble(tool, co, kernels, wanted):
        tp = wanted[name]
        r, = [v for v in rows if v['format']=='HC' and v['tp']==tp]
        check(r['host_ref'] == 1 and len(code) == r['code_bytes'] and
              ops['global_store_byte'] == (arm == 'trial'), 'missing HC dispatch or store')
        nops = [int(x)+1 for x in re.findall(r'^\s*s_nop (\d+)', body, re.M)]
        check(len(nops) == ops['s_nop'], 'nop shape')
        def count(prefix):
            return sum(c for op,c in ops.items() if op.startswith(prefix))
        records.append(dict(arm=arm,tp=tp,**{k:r[k] for k in KEYS[:-1]},instructions=sum(ops.values()),
                            barriers=ops['s_barrier'], delay_slots=sum(nops), lds_reads=count('ds_read'),
                            lds_writes=count('ds_write'), swizzles=ops['ds_swizzle_b32'], sha256=r['sha256']))
    return kernels, sorted(records,key=lambda r:r['tp'])


def build(tmp, work, env, cc, inputs, apply):
    def tool(name,*args):
        return sp.check_output([cc.with_name(name),*args],cwd=work,env=env,text=True)
    check('clang version 23.1.8' in tool(cc.name,'--version') and
          'LLD 23.1.8' in sp.check_output(['ld.lld','--version'],env=env,text=True), 'LLVM version')
    flags,_ = q.head.flags(q.hip.headers(tmp,inputs,env))
    flags += ['-Wno-pass-failed','-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    out = []
    for arm in ('control','trial','off'):
        if arm == 'trial':
            apply()
        defines = ['-D'+FLAG+'=1'] if arm == 'trial' else []
        obj = tmp/(arm+'.o')
        sp.run([cc,*flags,*defines,'-cuid=hcq262','-c',SOURCE,'-o',obj],check=True,cwd=work,env=env)
        if arm == 'off':
            check((tmp/'control.o').read_bytes() == obj.read_bytes(), 'compiled-out object differs')
            break
        kernels, rows = metrics(tool,obj,arm)
        out.extend(rows)
        if arm == 'control':
            original = kernels
            continue
        check(original.keys() == kernels.keys(), 'different kernel inventory')
        for key,x in original.items():
            y = kernels[key]
            if key.startswith('_ZN3nhc11read_kernel'):
                check(x[0][1] != y[0][1], 'unchanged HC kernel')
            else:
                check(x[0][1] == y[0][1] and elf.descriptor(x) == elf.descriptor(y) and x[2] == y[2],
                      'changed dense kernel')
    apply(True)
    print('PASS  hcq262 three linked gfx906 HC kernels, 30 unchanged, disabled object identical')
    return [{k:str(v) for k,v in row.items()} for row in out]


def load():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    with q.h.REPORT.open() as f:
        base = [r for r in csv.DictReader(f) if (r['build'],r['format']) == ('0066','HC')]
    check([(r['arm'],r['tp']) for r in rows] == [(a,t) for a in ('control','trial') for t in '124'], 'HC arms')
    for ref, a, b in zip(base,rows[:3],rows[3:],strict=True):
        check(all(ref[k] == a[k] for k in KEYS), 'control drift')
        check(all(a[k] == b[k] for k in KEYS[2:5]+('delay_slots',)), 'load, register or delay regression')
        check(int(b['group_segment_fixed_size']) == 8*int(a['tp'])*32*4 and
              all(int(b[k]) == 0 for k in KEYS[6:9]), 'LDS, scratch or spills')
        check(int(a['barriers']) == 8 and int(b['barriers']) == 7 and
              int(a['lds_reads'])-int(b['lds_reads']) == 10 and int(b['swizzles'])-int(a['swizzles']) == 5,
              'Q8 instruction mix')
        check(int(b['waits']) < int(a['waits']) and int(b['instructions']) < int(a['instructions']) and
              re.fullmatch('[a-f0-9]{64}',b['sha256']), 'HC code')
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
        print('PASS  hcq262 resource table and pinned controls')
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
            check(actual == expected,'HIP compiler records changed')
