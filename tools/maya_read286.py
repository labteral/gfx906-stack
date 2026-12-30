#!/usr/bin/env python3
"""Compare the actual 58, 62, 64 and 70 byte Linux AVX2 loops. No x86 execution."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_stage251 as stage
from maya_prepare import HERE, READ_LAYOUTS, TRIALS, digest, inventory, overlay, patch, require
from maya_stage251 import linux

DATA = HERE.parent / 'docs/data/maya-read286.csv'
STEPS = {'trit282': (58,), 'pack239': (6, 56), 'line247': (64,), 'tile238': (6, 64)}
ACTIVE = {prior: label for label, prior in READ_LAYOUTS.items()}
GCC = {'trit282':'trit281', 'pack239':'pack237', 'line247':'line246', 'tile238':'tile236'}


def results():
    def rows(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))
    records = rows(DATA)
    pairs = {}
    for label, steps in STEPS.items():
        name = GCC[label]
        old, new = (rows(DATA.with_name(f'maya-{name}{suffix}.csv')) for suffix in ('','-read286'))
        require(len(old) == len(new) == 8, 'GCC coverage')
        require([r for r in old if r['path']=='original'] == [r for r in new if r['path']=='original'],
                'different GCC control')
        for mode in ('fused','separate'):
            a, b = [r for r in records if r['layout']==label and r['delta']==mode]
            require(a['arm']=='control' and b['arm']=='read286' and a['bytes']==b['bytes']==str(sum(steps)),
                    'Clang table order')
            for record in (a,b):
                require(all(int(record[k]) > 0 for k in ('insns','uops','loads','noalias9','noalias20',
                                                         'ordered9','ordered20')), 'empty loop')
                require(all(re.fullmatch('[a-f0-9]{64}',record[k]) for k in ('object_sha256','loop_sha256')),
                        'missing object or loop digest')
            require(a['object_sha256'] != b['object_sha256'], 'same generated object')
            gcc = []
            for data, path in [(old,name), (new,name+'_read286')]:
                row, = [r for r in data if r['build']=='broadwell' and r['path']==path and
                        r['delta']==('fused' if mode=='fused' else 'unfused')]
                gcc.append(row)
            pairs[label,mode] = (a,b,*gcc)
    require(len(records)==16 and len({r['object_sha256'] for r in records})==8 and
            len({r['loop_sha256'] for r in records})==16, 'duplicate or missing loops')
    return pairs


def loops(text, steps, trial):
    bodies = re.findall(r'^_ZN4maya3ds44gguf9planes2324rowsILb([01])E\w*:[^\n]*\n(.*?)^\.Lfunc_end\d+:',
                        text, re.M | re.S)
    require(sorted(s for s, _ in bodies) == ['0','1'], 'missing reader')
    for s, body in sorted(bodies, reverse=True):
        fused = int(s)
        matches = [(tag, ops) for tag, ops in stage.blocks(body).items() if stage.opcodes(ops)['vpsignb']]
        require(len(matches) == 1, 'ambiguous reader loop')
        tag, ops = matches[0]
        code = ops[:ops.index('jne\t'+tag)+1]
        counts = stage.opcodes(code)
        require(not any(x.startswith(('j', 'call')) for x in code[:-1]), 'nonlinear dot')
        strides = sorted(int(o.split()[1][1:-1]) for o in code if o.startswith('addq'))
        require(strides == [*steps,288], 'wrong record or input stride')
        for op, total in [('vpsignb',8), ('vpmaddubsw',8), ('vpmaddwd',2), ('vpaddw',7), ('vcvtph2ps',1),
                          ('vpunpcklbw',1+trial), ('vpsraw',int(trial)), ('vcvtdq2ps',2),
                          ('vmulss',2-fused), ('vaddss',1-fused)]:
            require(counts[op] == total, 'unexpected ' + op)
        for suffix, n in [('ps',1),('ss',fused)]:
            require(sum(bool(re.fullmatch(r'vfmadd\d+'+suffix, x.split()[0])) for x in code) == n, 'FMA mode')
        if trial:
            require(any(x.startswith('vpsraw\t$11,') for x in code), 'wrong sign extension')
        yield 'fused' if fused else 'separate', code


def compile_reader(root, cc, env, mode):
    unit = linux.units()[7]
    require(unit['source'] == 'maya/src/ds4/ds4_iq_cpu.cpp', 'wrong translation unit')
    asm, obj = (linux.compile_one(root, env, cc, unit, 7, mode, assembly=flag) for flag in (True, False))
    rebuilt = root / 'reader.o'
    sp.run([cc, '--target=x86_64-linux-gnu', '-march=broadwell', '-fPIC', '-c', asm, '-o', rebuilt],
           cwd=root, env=env, check=True)
    require(rebuilt.read_bytes() == obj.read_bytes(), 'assembled and compiled reader differ')
    result = asm.read_text(), digest(obj)
    for path in (rebuilt, asm, obj):
        path.unlink()
    return result


def compare(root, cc, env, name):
    pristine = inventory(root/'maya')
    prior = TRIALS[name]
    overlay(root, prior)
    base, control = compile_reader(root, cc, env, name)
    patch(root, 'maya-read286.patch')
    off, disabled = compile_reader(root, cc, env, name)
    require(control == disabled and base == off, 'patch affected disabled reader')
    # 62 bytes is a compile-only comparison using the same two C++ flags.
    # Its separate correction path failed to improve for both row lengths.
    active = ACTIVE.get(name, 'tile286')
    require(TRIALS[active].flags('trial','CXX') == ['-DDS4_TEST_PLANES233=1','-DDS4_TEST_READ286=1'],
            'unexpected flags for reader')
    candidate, enabled = compile_reader(root, cc, env, active)
    require(disabled != enabled, 'same reader')
    patch(root, 'maya-read286.patch', True)
    overlay(root, prior, reverse=True)
    require(inventory(root/'maya') == pristine, 'patch reversal')
    mca = cc.with_name('llvm-mca')
    for trial, text, obj in ((False,base,control),(True,candidate,enabled)):
        for mode, code in loops(text, STEPS[name], trial):
            count = stage.mca(mca, env, code, 20)
            c9 = stage.mca(mca, env, code, 9)[0]
            strict9, strict20 = (stage.mca(mca, env, code, n, ordered=True)[0] for n in (9,20))
            yield dict(layout=name, bytes=sum(STEPS[name]), arm='read286' if trial else 'control', delta=mode,
                       insns=len(code), uops=count[1], loads=count[2], stores=count[3],
                       noalias9=c9, ordered9=strict9, noalias20=count[0], ordered20=strict20,
                       object_sha256=obj, loop_sha256=sha256(stage.normalized([code], text).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('maya','llama','inputs','link-inputs'):
        parser.add_argument('--'+name, type=Path, required=name!='link-inputs')
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    opt.isolated = True
    with tempfile.TemporaryDirectory() as name:
        root = Path(name).resolve()
        cc, env = linux.seed(root, opt)
        data = [row for layout in STEPS for row in compare(root, cc, env, layout)]
    output = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    output.writeheader()
    output.writerows(data)


if __name__ == '__main__':
    main()
