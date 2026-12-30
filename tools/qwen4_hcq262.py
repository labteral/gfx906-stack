#!/usr/bin/env python3
"""Test either Q8_1 stores or DPP folds in Strata's narrow HC reader in isolation."""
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
FOLD = 'STRATA_TEST_HCF266'
FOLD_TABLE = TABLE.with_name('qwen4-hcf266.csv')
KEYS = ('code_bytes', 'waits', 'loads16', 'vgpr_count', 'sgpr_count',
        'group_segment_fixed_size', 'private_segment_fixed_size', 'vgpr_spill_count',
        'sgpr_spill_count', 'sha256')


def stage(work, flag=FLAG):
    check(flag in (FLAG, FOLD), 'unknown HC variant')
    patch, expected = ((PATCH.with_name('qwen4-hcf266.patch'), '437fbe15712a35d1933324f8b0cc1aaab76bf4d2')
                       if flag == FOLD else (PATCH, '17dd7ddafaacdcdf7702dea30e882575c7005f55'))
    return overlay(work, patch, HC, expected)


def overlay(work, patch, target, expected):
    q.h.restore(work)
    before = snapshot(work)
    data = patch.read_bytes()
    stats = run(work, ['git','apply','--no-index','--numstat','-'], data=data, stage='narrow patch scope')
    check([Path(s.split('\t')[-1]) for s in stats.decode().splitlines()] == [target], 'unexpected patch scope')

    def apply(reverse=False):
        run(work, ['git','apply','--no-index','--whitespace=error-all',*(['-R'] if reverse else []),'-'],
            data=data, stage=patch.name)
    apply()
    after = snapshot(work)
    check(q.h.blob(work/target) == expected, 'changed narrow source')
    apply(True)
    check(snapshot(work) == before, 'failed reversal')
    return before, after, apply


def replay(work, before, after, sanitize, flag=FLAG):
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
        sp.run([env.get('CXX','clang++'), *args, f'-D{flag}={trial}', HERE/'qwen4_hcq262.cpp', '-o',exe],
               cwd=work, env=env, check=True, timeout=180)
        result = sp.run([exe], cwd=work, env=env, capture_output=True, timeout=180)
        check(result.returncode == 0, 'simulation failed: '+result.stderr.decode(errors='replace')[:400])
        if trial:
            pattern = (rb'hcf266 rejected [1-9]\d* incorrect mixed values\n' if flag == FOLD else
                       rb'hcq262 rejected [1-9]\d* incorrect headers\n')
            check(re.fullmatch(pattern,result.stderr), 'missing mutation')
            print(result.stderr.decode().strip())
        else:
            check(not result.stderr, 'unexpected reference diagnostic')
        blobs.append(result.stdout)
    # R with its stride, low rank, scales, injection, mixed, Q8, partials and guards.
    words = sum(t*(8192+16*(flags&1)+256+4+4+2048+64*9) + 64*80 + 6*8
                for t in range(1,5) for flags in range(8))
    check(len(blobs[0]) == words*4 and blobs[0] == blobs[1], 'different HC outputs')
    print(f'PASS  {flag} 32 windows, 2560 Q8 blocks, {words*4} identical bytes including guards')


def check_dpp(body, ops, expected):
    # Check the final operands, including directions, masks and edge behavior.
    forms = ('quad_perm:[1,0,3,2]', 'quad_perm:[2,3,0,1]', 'row_shl:4', 'row_shr:4', 'row_ror:8')
    actual = re.findall(r'^\s*v_add_f32_dpp v\d+, (v\d+), \1 (\S+) row_mask:0xf bank_mask:0xf bound_ctrl:1',
                        body, re.M)
    check(len(actual) == ops['v_add_f32_dpp'] == sum(expected) and
          tuple(sum(op == form for _,op in actual) for form in forms) == expected, 'DPP operands')
    return len(actual)


def fold_metrics(body, ops, count, tp, trial):
    counts = {1:(16,8,0,0,0), 2:(32,16,4,4,0), 4:(72,40,16,8,16)}
    dpp = check_dpp(body, ops, counts[tp] if trial else (0,)*5)
    return dict(dpp_adds=dpp, adds=count('v_add_f32'), selects=count('v_cndmask_b32'))


def metrics(tool, obj, arm, flag=FLAG):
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
              ops['global_store_byte'] == (flag == FLAG and arm == 'trial'), 'missing HC dispatch or store')
        nops = [int(x)+1 for x in re.findall(r'^\s*s_nop (\d+)', body, re.M)]
        check(len(nops) == ops['s_nop'], 'nop shape')
        def count(prefix):
            return sum(c for op,c in ops.items() if op.startswith(prefix))
        extra = fold_metrics(body,ops,count,tp,arm=='trial') if flag == FOLD else {}
        records.append(dict(arm=arm,tp=tp,**{k:r[k] for k in KEYS[:-1]},instructions=sum(ops.values()),
                            barriers=ops['s_barrier'], delay_slots=sum(nops), lds_reads=count('ds_read'),
                            lds_writes=count('ds_write'), swizzles=ops['ds_swizzle_b32'], **extra, sha256=r['sha256']))
    return kernels, sorted(records,key=lambda r:r['tp'])


def build(tmp, work, env, cc, inputs, apply, flag=FLAG, *, inspect=metrics, prefix='_ZN3nhc11read_kernel'):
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
        defines = ['-D'+flag+'=1'] if arm == 'trial' else []
        obj = tmp/(arm+'.o')
        sp.run([cc,*flags,*defines,'-cuid=hcq262','-c',SOURCE,'-o',obj],check=True,cwd=work,env=env)
        if arm == 'off':
            check((tmp/'control.o').read_bytes() == obj.read_bytes(), 'compiled-out object differs')
            break
        kernels, rows = inspect(tool,obj,arm,flag)
        out.extend(rows)
        if arm == 'control':
            original = kernels
            continue
        check(original.keys() == kernels.keys(), 'different kernel inventory')
        changed = 0
        for key,x in original.items():
            y = kernels[key]
            if key.startswith(prefix):
                check(x[0][1] != y[0][1], 'unchanged trial kernel')
                changed += 1
            else:
                check(x[0][1] == y[0][1] and elf.descriptor(x) == elf.descriptor(y) and x[2] == y[2],
                      'unrelated kernel changed')
    apply(True)
    print(f'PASS  {flag} {changed} linked gfx906 kernels changed, {len(original)-changed} unchanged, disabled object identical')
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


def load_fold():
    controls = load()[:3]
    with FOLD_TABLE.open() as f:
        rows = list(csv.DictReader(f))
    for ref, a, b, pairs in zip(controls, rows[:3], rows[3:], (12,28,60), strict=True):
        check(all(a[k] == v for k,v in ref.items()), 'HC control mismatch')
        check(b['arm']=='trial' and b['tp']==a['tp'], 'wrong trial width')
        stable = KEYS[2:-1]+('barriers','delay_slots','lds_reads')
        check(all(a[k] == b[k] for k in stable), 'resource regression')
        extra = 32 if a['tp']=='4' else 0
        check(a['dpp_adds']=='0' and int(b['dpp_adds'])==2*pairs+extra, 'DPP adds')
        for key, delta in [('adds',pairs),('selects',-pairs),('swizzles',-pairs-extra),('lds_writes',-extra//8)]:
            check(int(b[key])-int(a[key])==delta, 'changed fold mix: '+key)
        check(all(0 < int(b[k]) < int(a[k]) for k in ('code_bytes','waits','instructions')) and
              re.fullmatch('[a-f0-9]{64}',b['sha256']) and a['sha256']!=b['sha256'], 'HC fold code')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--strata',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--clang',type=Path)
    parser.add_argument('--hcf266',action='store_true',help='test DPP folds instead of the Q8_1 store overlay')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-table',action='store_true')
    mode.add_argument('--sanitize',action='store_true')
    opt = parser.parse_args()
    check(bool(opt.strata)==bool(opt.inputs)==bool(opt.clang),'supply --strata, --inputs and --clang together')
    flag = FOLD if opt.hcf266 else FLAG
    expected = load_fold() if opt.hcf266 else load()
    if opt.check_table:
        check(not opt.strata,'omit build flags for a table check')
        print(f'PASS  {flag} resource table and pinned controls')
        sys.exit(0)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp/'source'
        work.mkdir()
        before, after, apply = stage(work,flag)
        replay(work,before,after,opt.sanitize,flag)
        if opt.strata:
            env = q.staged.environment(tmp,opt.clang)
            env['GIT_CEILING_DIRECTORIES'] = str(tmp)
            q.h.project_headers(work,opt.strata.resolve(),env)
            actual = build(tmp,work,env,opt.clang,opt.inputs.resolve(),apply,flag)
            check(actual == expected,'HIP compiler records changed')
