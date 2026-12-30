#!/usr/bin/env python3
"""Replay the three single-position IQ2_XXS loops from the pinned x86-64 Linux translation units."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_linux as linux
from maya_stage251 import blocks, mca, normalized, opcodes
from maya_prepare import TRIALS, inventory, overlay, require

FIELDS = ('arm','object_sha256','loop_sha256','instructions','uops','loads','stores',
          'noalias9','ordered9','noalias576','ordered576')


def body(text, symbol):
    parts = re.findall(r'^_ZN\w*'+symbol+r'\w*:[^\n]*\n(.*?)^\.Lfunc_end\d+:',text,re.M|re.S)
    require(len(parts)==1,'ambiguous IQ2 specialization')
    return blocks(parts[0])


def through(code, jump):
    require(code.count(jump)==1,'missing or repeated loop branch')
    return code[:code.index(jump)+1]


def validate(arm, code, branches):
    jumps = [line for line in code if line.startswith(('j','call','ret'))]
    require(jumps==branches,arm+' control flow changed')
    count = opcodes(code)
    if arm=='prepare':
        require(count['vinsertf128']+count['vinserti128']+count['vperm2f128']+count['vperm2i128']==8 and
                code[-4:-1]==['addq\t$292, %rax','addq\t$256, %r9','cmpq\t$2304, %r9'] and
                count['vpsignb']==0,'input layout changed')
    else:
        require(count['vpsignb']==count['vpmaddubsw']==count['vpmaddwd']==8 and count['vcvtdq2ps']==1 and
                sum(v for k,v in count.items() if k.startswith('vfmadd') and k.endswith('ps'))==1 and
                count['vcvtph2ps']==int(arm=='signs263') and
                sum(line.startswith('addq\t$66,') for line in code)==1,'wrong IQ2 dot shape')
    return code


def basic(text):
    # Clang 23.1.8. The first IQ2_XXS specialization has one activation and
    # two sign paths. Trace only the two-table branch, using normal F16 scales.
    b = body(text,'18own_rowsE')
    limit = 'jb\t.LBB7_478'
    yes = 'jne\t.LBB7_482'
    pair = through(b['.LBB7_478'],limit)
    require('movq\t$-2, %rsi' in b['.LBB7_477'] and 'addq\t$2, %rsi' in pair and
            'cmpq\t$6, %rsi' in pair and 'g_ks64' in b['.LBB7_477'][-1],'expected four pairs')
    tail = through(b['.LBB7_478'][len(pair):],yes)
    full = b['.LBB7_477']+4*pair+tail+b['.LBB7_482']+b['.LBB7_476']
    return validate('basic',full,[limit]*4+['je\t.LBB7_475',yes,'jmp\t.LBB7_476','je\t.LBB7_463'])


def upstream(text):
    b = body(text,'2a25rows2ILi1ELi1ELi1E')
    # One steady-state iteration includes preparation for the next block.
    code = through(b['.LBB7_2'],'jne\t.LBB7_6')+b['.LBB7_6']
    code += through(b['.LBB7_7'],'jne\t.LBB7_9')+b['.LBB7_9']
    require(opcodes(code)['vpbroadcastd']==8,'expected eight scale broadcasts')
    return validate('iq2v263',code,['je\t.LBB7_5','jne\t.LBB7_6','jne\t.LBB7_9','je\t.LBB7_10'])


def paired(text):
    b = body(text,'8signs263L4rowsE')
    require(len(b)==4,'unexpected number of paired blocks')
    setup, _, dot, _ = b
    def loop(key,arm):
        branch = 'jne\t'+key
        return validate(arm,through(b[key],branch),[branch])
    return loop(setup,'prepare'),loop(dot,'signs263')


def compile_unit(root, env, cc, index, mode):
    unit = linux.units()[index]
    name = 'ds4_iq_cpu.cpp' if index==7 else 'iq2v_rows.cpp'
    require(Path(unit['source']).name==name,'unexpected source file')
    asm,obj = (linux.compile_one(root,env,cc,unit,index,mode,assembly=flag) for flag in (True,False))
    rebuilt = obj.with_suffix('.rebuilt.o')
    sp.run([cc,'--target=x86_64-linux-gnu','-march=broadwell','-fPIC','-c',asm,'-o',rebuilt],
           cwd=root,env=env,check=True)
    require(rebuilt.read_bytes()==obj.read_bytes(),'assembled and compiled objects differ')
    return asm.read_text(),linux.digest(obj)


def measure(arm, data, code, exe, env):
    text, digest = data
    alias, uops, loads, stores = mca(exe,env,code,9,False)
    ordered = mca(exe,env,code,9,True)[0]
    require(stores=={'basic':1,'iq2v263':1,'prepare':8,'signs263':0}[arm],'unexpected stores')
    require(arm!='prepare' or loads==8,'input load count changed')
    large = ('','') if arm=='prepare' else tuple(mca(exe,env,code,576,o)[0] for o in (False,True))
    return (arm,digest,hashlib.sha256(normalized([code],text).encode()).hexdigest(),
            len(code),uops,loads,stores,alias,ordered,*large)


def run(root, args):
    cc, env = linux.seed(root,args)
    exe = cc.with_name('llvm-mca')
    before = inventory(root/'maya')
    original = compile_unit(root,env,cc,7,'block')
    second = compile_unit(root,env,cc,30,'block')
    spec = TRIALS['signs263']
    overlay(root,spec)
    trial = compile_unit(root,env,cc,7,'signs263')
    overlay(root,spec,reverse=True)
    require(inventory(root/'maya')==before,'IQ2 sources did not reverse')
    first = basic(original[0])
    require(normalized([first],original[0])==normalized([basic(trial[0])],trial[0]),
            'baseline instructions changed inside the pilot')
    prep, dot = paired(trial[0])
    return [measure(arm,data,loop,exe,env) for arm,data,loop in (
        ('basic',original,first),('iq2v263',second,upstream(second[0])),
        ('signs263',trial,dot),('prepare',trial,prep))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('maya','llama','inputs','link-inputs'):
        parser.add_argument('--'+name,type=Path,required=name!='link-inputs')
    parser.add_argument('--clang',default='clang++')
    parser.set_defaults(isolated='signs263')
    with tempfile.TemporaryDirectory(prefix='maya-signs-linux-') as name:
        rows = run(Path(name).resolve(),parser.parse_args())
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(FIELDS)
    writer.writerows(rows)
