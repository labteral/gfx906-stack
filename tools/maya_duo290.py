#!/usr/bin/env python3
"""Check adjacent IQ1_S outputs and compare equal work in the Broadwell scheduling model."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_iq1_single as single
import maya_read286 as reader
from maya_stage251 import blocks, linux, mca, opcodes
from maya_prepare import TRIALS, digest, inventory, overlay, patch, require
from maya_policy_replay import write

DATA = reader.DATA.with_name('maya-duo290.csv')
BUILDS = ('linux-clang', 'mingw-broadwell', 'mingw-attr')
ARMS = ('tile286', 'duo290')
FIELDS = ('build', 'arm', 'rows', 'insns', 'uops', 'loads', 'stores', 'cycles9', 'ordered9',
          'cycles20', 'ordered20', 'loop_sha256')


def inner(asm, paired, clang, metadata=6):
    """Select the fused specialization, omitting the fallback for odd row counts."""
    if clang:
        body, = re.findall(r'^_ZN4maya3ds44gguf9planes2324rowsILb1E\w*:[^\n]*\n(.*?)^\.Lfunc_end\d+:',
                           asm, re.M | re.S)
        parts = blocks(body).items()
    else:
        body, = re.findall(r'^_ZN9planes2324rowsILb1EEEv\w+:\n(.*?)\.seh_endproc', asm, re.M | re.S)
        parts = [(t, [line.strip() for line in text.splitlines()]) for t, text in
                 re.findall(r'^(\.L\d+):\n((?:\t[^\n]+\n)+?\tjne\t\1\n)', body, re.M)]
    count = 2 if paired else 1
    choices = []
    for tag, ops in parts:
        end = 'jne\t' + tag
        if end in ops:
            code = ops[:ops.index(end)+1]
            if opcodes(code)['vpsignb']==8*count:
                choices.append(code)
    require(len(choices)==1, 'ambiguous fused loop')
    code = choices[0]
    ops = opcodes(code)
    require(not any(x.startswith(('j','call')) for x in code[:-1]), 'branch inside fused block')
    steps = sorted(int(o.split()[1][1:-1]) for o in code if o.startswith('addq'))
    require(metadata in (6,10,12) and steps==[metadata,64,288], 'wrong metadata, weight or input stride')
    for op, total in [('vpmaddubsw',8*count),('vpmaddwd',count+1),('vpaddw',7*count),
                      ('vcvtph2ps',int(metadata!=12)),('vcvtdq2ps',count+1),('vpsraw',int(metadata==6))]:
        require(ops[op]==total, 'unexpected '+op)
    updates = [s for s in code if s.startswith('vfmadd')]
    require(len(updates)==count+1 and sum('%ymm' in x for x in updates)==count and
            sum(x.split()[0].endswith('ss') for x in updates)==1-int(paired), 'wrong block FMAs')
    return code


def measure(build, arm, asm, exe, env, metadata=6):
    paired = arm=='duo290' or metadata!=6
    code = inner(asm, paired, build=='linux-clang', metadata)
    # Model 18 and 40 weight blocks in both arms. A control iteration handles
    # one output, a paired iteration two. Neither includes the row epilogue.
    rows = 2 if paired else 1
    passes = 2//rows
    cycles, uops, loads, stores = mca(exe, env, code, 20*passes)
    a, b, d = (mca(exe, env, code, n*passes, ordered=order)[0] for n, order in
               ((9,False),(9,True),(20,True)))
    signature = sha256(('\n'.join(code)+'\n').encode()).hexdigest()
    return dict(zip(FIELDS,(build,arm,rows,len(code),uops,loads,stores,a,b,cycles,d,signature),strict=True))


def clang_build(root, args):
    args.isolated = True
    cc, env = linux.seed(root, args)
    start = inventory(root/'maya')
    overlay(root, TRIALS['tile286'])
    base = reader.compile_reader(root,cc,env,'tile286')
    patch(root,'maya-duo290.patch')
    require(reader.compile_reader(root,cc,env,'tile286')==base, 'changed disabled Clang object')
    test = reader.compile_reader(root,cc,env,'duo290')
    require(test[1]!=base[1], 'unchanged paired object')
    overlay(root, TRIALS['duo290'], reverse=True)
    require(inventory(root/'maya')==start, 'incomplete Linux rollback')
    with reader.DATA.open() as f:
        control, = [r for r in csv.DictReader(f) if (r['layout'],r['arm'],r['delta'])==
                    ('tile238','read286','fused')]
    require(base[1]==control['object_sha256'], 'wrong Linux baseline')
    return [measure(BUILDS[0],arm,data[0],cc.with_name('llvm-mca'),env)
            for arm,data in zip(ARMS,(base,test),strict=True)]


def fixture(root, args):
    def run(cmd):
        return sp.run(cmd, check=True, stdout=sp.PIPE, cwd=root, timeout=180)

    single.prepare(args.maya.resolve(),root,run)
    flags = single.add_planes(root,'tile236')
    apply = ['git','apply','-p3','--no-index','--whitespace=error']
    header = root/'maya_tile236.hpp'
    original = digest(header)
    changes = [single.TOOLS/name for name in ('maya-read286.patch','maya-duo290.patch')]
    opts = ['-std=c++20','-fno-fast-math','-ffp-contract=off',*flags,'-DMAYA_PLANES_CHECK','-DDS4_TEST_READ286=1']

    def build(attr, active):
        p = root/'reader.s'
        run([args.gcc,*opts,*(['-DDS4_TEST_DUO290=1'] if active else []),'-O3',
             *([] if attr else ['-march=broadwell']),'-S','maya_iq1_single.cpp','-o',p.name])
        return p.read_text()

    run([*apply,changes[0]])
    baseline = [build(attr,False) for attr in (False,True)] if args.gcc else []
    run([*apply,changes[1]])
    cc = shlex.split(os.environ.get('CXX','c++'))
    sanitize = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
                '-fno-omit-frame-pointer'] if args.sanitize else ['-O2']
    run([*cc,*opts,'-DDS4_TEST_DUO290=1','-DMAYA_EMULATE',*sanitize,'maya_iq1_single.cpp','-o','emu'])
    require(run(['./emu']).stdout==single.DATA.read_bytes(), 'wrong paired output or lane order')
    print('PASS  duo290 emulated rows, integer lanes, all correction modes and tails',file=sys.stderr)
    results = []
    for attr, base in enumerate(baseline):
        require(build(attr,False)==base, 'changed disabled GCC assembly')
        trial = build(attr,True)
        for arm, asm in zip(ARMS,(base,trial),strict=True):
            results.append(measure(BUILDS[1+attr],arm,asm,Path(args.clang).with_name('llvm-mca'),os.environ))
    for change in reversed(changes):
        run([*apply,'-R',change])
    require(digest(header)==original, 'incomplete fixture rollback')
    return results


def load():
    with DATA.open(newline='') as f:
        data = csv.DictReader(f)
        require(tuple(data.fieldnames or ())==FIELDS,'wrong paired columns')
        return [{k:int(v) if k in FIELDS[2:-1] else v for k,v in row.items()} for row in data]


def audit(data):
    require([(r['build'],r['arm']) for r in data]==[(b,a) for b in BUILDS for a in ARMS],
            'missing paired comparisons')
    for i, row in enumerate(data):
        require(row['rows']==1+i%2 and all(type(row[k]) is int and row[k]>0 for k in FIELDS[3:-1]
                if k!='stores') and row['stores']==0, 'wrong modeled work or unexpected stores')
        require(row['cycles9']==row['ordered9'] and row['cycles20']==row['ordered20'] and
                row['cycles9']<row['cycles20'] and row['insns']<=row['uops'], 'inconsistent schedules')
        require(re.fullmatch('[a-f0-9]{64}',row['loop_sha256']), 'invalid loop hash')
        if i%2:
            require(row['loop_sha256']!=data[i-1]['loop_sha256'], 'unchanged loop')
    _, clang, _, gcc = reader.results()[('tile238','fused')]
    for j, base in enumerate((clang, gcc, gcc)):
        require(all(int(base[k])==data[2*j][k] for k in ('insns','uops','loads','stores')),
                'wrong reader control')


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for k in ('maya','llama','inputs','link-inputs'):
        parser.add_argument('--'+k,type=Path)
    parser.add_argument('--clang',default='clang++')
    parser.add_argument('--gcc',help='MinGW x86-64 compiler, also enables Linux Clang analysis')
    parser.add_argument('--sanitize',action='store_true')
    args = parser.parse_args()
    if not args.maya:
        if args.sanitize or args.gcc or args.llama or args.inputs or args.link_inputs:
            parser.error('specify --maya to compile')
        audit(load())
        print('PASS  duo290 paired work counts, loop digests and reader controls')
        return
    if args.gcc and not (args.llama and args.inputs):
        parser.error('supply --llama and --inputs to analyze the full Linux unit')
    args.clang = str(Path(shutil.which(args.clang) or args.clang).absolute())
    with tempfile.TemporaryDirectory() as name:
        suffix = fixture(Path(name).resolve(),args)
    if args.gcc:
        with tempfile.TemporaryDirectory() as name:
            data = clang_build(Path(name).resolve(),args)+suffix
        audit(data)
        write(data)


if __name__=='__main__':
    main()
