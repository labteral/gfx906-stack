#!/usr/bin/env python3
"""Replay three-position HC on Strata 0066 and inspect the optional gfx906 kernel."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from qwen4_fc210 import check, fn, between, q
from qwen4_offline import replace, run, snapshot

HERE = Path(__file__).resolve().parent
PATCH = HERE/'qwen4-hc235.patch'
DATA = HERE.parent/'docs/data/qwen4-hc235.csv'
SOURCE = q.head.NARROW
HC = q.CUDA/'gfx906_narrow_hc.cuh'
SWITCH = 'STRATA_TEST_HC235'
FLAG = 'STRATA_GFX906_HC235'
FIELDS = ('tp','products','code_bytes','vgpr_count','sgpr_count','group_segment_fixed_size',
          'private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','loads16','waits','vm_waits','sha256')


def stage(work):
    q.h.restore(work)
    base = snapshot(work)
    data = PATCH.read_bytes()
    stats = run(work,['git','apply','--no-index','--numstat','-'],data=data,stage='scope')
    check([Path(s.split('\t')[-1]) for s in stats.decode().splitlines()]==[SOURCE,HC],'wrong overlay scope')
    def apply(reverse=False):
        run(work,['git','apply','--no-index','--whitespace=error-all',*(['-R'] if reverse else []),'-'],
            data=data,stage='HC235 overlay')
    apply()
    after = snapshot(work)
    check(q.h.blob(work/SOURCE)=='b4bcf9c87ab414b53a57d21c8d7745daa0f998d6' and
          q.h.blob(work/HC)=='6d31e44ac6242be5ad3bdb36e91524d732664201','changed HC source')
    apply(True)
    check(snapshot(work)==base,'incomplete reversal')
    apply()
    return after,apply


def adapter(source, *, three=True):
    # Inline the templated folds so every exchange suspends its lane. The first
    # five XORs remain within a half-wave. XOR 32 crosses the half-wave boundary.
    raw = source[HC.name].decode()
    explicit = 'template <int M, int BIT, bool Reader = false>'
    tagged = explicit in raw
    fold = fn(raw,explicit if tagged else 'template <int M, int BIT>')
    inner = fold[fold.index('\n')+1:fold.rindex('}')]
    text = between(raw,'namespace nhc {','template <int BIT>') + between(
        raw,'__device__ __forceinline__ float dot8','template <int TP>\n__launch_bounds__')+'}\n'
    def inline(m):
        reader = 'constexpr bool Reader=true; ' if tagged else ''
        return ('{ '+reader+'constexpr int M='+m[1]+', BIT='+m[2]+'; float* v=q;\n'+inner+' }')
    args = ', true' if tagged else ''
    text,n = re.subn(r'fold<([^,]+), (\d+)'+args+r'>\(q\);',inline,text)
    check(n==(14 if three else 12),'unexpected fold count')
    text = re.sub(r'xperm<(\w+)>\((\w+(?:\[\w+\])?)\)',r'SHUFFLE(\1,\2)',text)
    check('xperm<' not in text and 'fold<' not in text,'missing collective')
    text = text.replace('__device__ __forceinline__ ','')
    text = replace(text,'void down_block(','Lane down_block(')
    text = replace(text,'void up_block(','Lane up_block(')
    text = replace(text,'float s = __uint_as_float(w.x << 16)', '++dots; float s = __uint_as_float(w.x << 16)')
    text = replace(text,'if (l < V) p[','if (l < V) assert(idx>=0 && idx<V && !(indices[half][wv][idx]++));\n        if (l < V) p[')
    text = replace(text,'if (mine) gate[','if (mine) assert(t<TP && row<32 && !(owners[wv][t][row]++));\n        if (mine) gate[')
    text = re.sub(r'^#pragma unroll.*\n','',text,flags=re.M)
    if three:
        text = replace(text,'q[0] = keep + SHUFFLE(8,send);',
                       'q[0] = keep + SHUFFLE(8,wrong ? keep : send);',2)
    launch = between(source[SOURCE.name].decode(),'    const auto st = static_cast<cudaStream_t>(stream);',
                     '    check_launch("hyper-connection read");')
    launch = launch[launch.index('\n')+1:]
    launch = replace(launch,'<<<nhc::DOWN + nhc::UP, 256, 0, st>>>','',4 if three else 3)
    return text+'\nvoid select_hc(int T) {\n    nhc::Args m{};\n'+launch+'}\n'


def run_host(work, source, sanitize):
    (work/'active.inc').write_text(adapter(source))
    env = {k:v for k,v in os.environ.items() if not k.startswith(('STRATA_','GIT_'))}
    args = ['-std=c++20','-fno-strict-aliasing','-fno-fast-math','-ffp-contract=off','-I.',
            '-D'+SWITCH+'=1']
    if sanitize:
        args += ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    else:
        args += ['-O2']
    exe = work/'replay'
    sp.run([env.get('CXX','clang++'),*args,HERE/'qwen4_hc235.cpp','-o',exe],check=True,cwd=work,env=env,timeout=180)
    for flag in (None,'','0','10','01','-1','1'):
        cfg = env if flag is None else dict(env,**{FLAG:flag})
        sp.run([exe,'3' if flag=='1' else '4'],check=True,cwd=work,env=cfg,timeout=180)
    print('PASS  original dispatch with seven runtime settings and widths 1 to 4',flush=True)


def products(tp):
    return tp*(256+256+4)*8192


def build(tmp,work,env,cc,inputs,apply):
    def tool(name,*args):
        return sp.check_output([cc.with_name(name),*args],cwd=work,env=env,text=True)
    check('clang version 23.1.8' in tool(cc.name,'--version') and
          'LLD 23.1.8' in sp.check_output(['ld.lld','--version'],env=env,text=True),'LLVM version')
    flags,_ = q.head.flags(q.hip.headers(tmp,inputs,env))
    flags += ['-Wno-pass-failed','-Wno-cuda-compat','-Wno-deprecated-declarations','-Wno-unused-value']
    for arm in ('trial','control','off'):
        if arm=='control':
            apply(True)
        if arm=='off':
            apply()
        obj = tmp/(arm+'.o')
        active = arm=='trial'
        defines = ['-D'+SWITCH+'=1'] if active else []
        sp.run([cc,*flags,*defines,'-cuid=hc235','-c',SOURCE,'-o',obj],check=True,cwd=work,env=env)
        check((FLAG.encode()+b'\0' in obj.read_bytes())==active,'runtime switch presence')
        if arm=='off':
            check((tmp/'control.o').read_bytes()==obj.read_bytes(),'compiled out binary differs')
            continue
        records = list(q.h.inspect(tool,obj,'0066',False,extra_hc=active))
        group = [r for r in records if r['format']=='HC']
        if active:
            extra, = [r for r in group if r['tp']==3]
            check(extra['host_ref']==1,'no host launch')
            saved = [r for r in records if r!=extra]
            matched = [{**r,'products':products(r['tp'])} for r in group if r['tp'] in (3,4)]
        else:
            check(len(records)==33 and records==saved,'pre-existing kernel changed')
    print('PASS  all 33 original kernel records match, 1 additional launch, byte-exact compiled-out object')
    return [{k:str(r[k]) for k in FIELDS} for r in matched]


def table():
    with DATA.open(newline='') as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames)==FIELDS,'unexpected columns')
        rows = list(reader)
    with q.h.REPORT.open(newline='') as f:
        ref, = [r for r in csv.DictReader(f) if (r['build'],r['format'],r['tp'])==('0066','HC','4')]
    check([r['tp'] for r in rows]==['3','4'] and
          all(rows[1][k]==ref[k] for k in FIELDS if k!='products'),'padded control mismatch')
    for r in rows:
        t = int(r['tp'])
        check(int(r['products'])==products(t) and int(r['group_segment_fixed_size'])==4*(10*t*32+16),
              'row arithmetic or LDS')
        check(all(int(r[f])==0 for f in FIELDS[6:9]) and re.fullmatch('[a-f0-9]{64}',r['sha256']),
              'spill, private storage or digest')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--strata',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--clang',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sanitize',action='store_true')
    mode.add_argument('--check-table',action='store_true')
    args = parser.parse_args()
    check(bool(args.strata)==bool(args.inputs)==bool(args.clang),'supply --strata, --inputs and --clang together')
    expected = table()
    if args.check_table:
        check(not args.strata,'omit build flags for the table check')
        print('PASS  three-position HC product counts and reference kernel')
        return
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp/'source'
        work.mkdir()
        source,apply = stage(work)
        run_host(work,source,args.sanitize)
        if args.strata:
            env=q.staged.environment(tmp,args.clang)
            env['GIT_CEILING_DIRECTORIES']=str(tmp)
            q.h.project_headers(work,args.strata.resolve(),env)
            actual = build(tmp,work,env,args.clang,args.inputs.resolve(),apply)
            check(actual==expected,'HIP compiler records changed')


if __name__=='__main__':
    main()
