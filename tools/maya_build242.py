#!/usr/bin/env python3
"""Check or time IQ1_S conversion only, for the 70/62-byte or 58-byte copies."""
import argparse
import csv
from itertools import product
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_iq1_single import TOOLS, prepare, require
from maya_policy_replay import write

DATA = TOOLS.parent/'docs/data/maya-build242.csv'
FIELDS = ('block','matrices','round','arm','ns')


def audit(rows,blocks=(70,62)):
    expected = list(product(blocks,(3,2),range(1,10),range(3)))
    require([tuple(r[k] for k in FIELDS[:-1]) for r in rows]==expected,'unexpected trial order')
    require(all(r['ns']>0 for r in rows),'nonpositive duration')
    out = []
    for block,count in product(blocks,(3,2)):
        values = [r['ns'] for r in rows if r['block']==block and r['matrices']==count]
        pairs = [(min(a,c),b) for a,b,c in zip(values[::3],values[1::3],values[2::3])]
        out.append(dict(block=block,matrices=count,bytes_checked=block*count*46080,
                        control_us=f'{statistics.median(c for c,b in pairs)/1000:.3f}',
                        table_us=f'{statistics.median(b for c,b in pairs)/1000:.3f}',
                        median_ratio=f'{statistics.median(c/b for c,b in pairs):.4f}',
                        wins=sum(b<c for c,b in pairs),trials=len(pairs)))
    return out


def parse(lines):
    reader = csv.DictReader(lines)
    require(tuple(reader.fieldnames or ())==FIELDS,'wrong timing columns')
    return [{k:int(v) for k,v in r.items()} for r in reader]


def encoder(tmp,blocks):
    # Exclude only the AVX2 decoders and dot products. The benchmark can
    # run natively on any little-endian host with a C++20 compiler.
    header=(TOOLS/'maya_tile236.hpp').read_text()
    body,marker,_=header.partition('// out[32*t+4*g+c]')
    body,n=re.subn(r'^IQ_F16C inline void decode\(.*?^\}', '',body,flags=re.M|re.S)
    require(marker and n==2 and body.count('inline void encode')==2,'encoder extraction changed')
    if 58 in blocks:
        trit,marker,_=(TOOLS/'maya_trit281.hpp').read_text().partition('IQ_F16C inline __m256i unpack281(')
        require(marker and trit.count('inline void encode282(')==1,'ternary encoder extraction changed')
        (tmp/'maya_trit281.hpp').write_text(trit)
    (tmp/'encoder.inc').write_text(body+'}\n')


def run(maya,timed,sanitize,cross,blocks=(70,62)):
    with tempfile.TemporaryDirectory(prefix='maya-build242-') as name:
        tmp=Path(name)
        def command(args):
            return sp.run(args,cwd=tmp,check=True,stdout=sp.PIPE,timeout=180)
        prepare(maya.resolve(),tmp,command)
        encoder(tmp,blocks)
        rows=[]
        for block in blocks:
            flags=['-std=c++20','-I',tmp]
            if block==62:
                flags.append('-DMAYA_PACK237=1')
            if block==58:
                flags.append('-DMAYA_TRIT281=1')
            if sanitize:
                flags+=['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
            else:
                flags+=['-O3']
            for compiler in cross:
                command([*shlex.split(compiler),*flags,'-c',TOOLS/'maya_build242.cpp','-o','target.o'])
            exe=tmp/'encode'
            command([*shlex.split(os.environ.get('CXX','c++')),*flags,TOOLS/'maya_build242.cpp','-o',exe])
            raw=command([exe,*(['time'] if timed else [])]).stdout
            if timed:
                rows.extend(parse([','.join(FIELDS),*raw.decode('ascii').splitlines()]))
            else:
                require(not raw,'unexpected output')
                if block==58:
                    print('PASS  all 4,194,304 ordered grid pairs in 262,144 blocks')
                print(f'PASS  {block} bytes per block, {5*46080*block} identical bytes')
        if timed:
            audit(rows,blocks)
            write(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--maya',type=Path)
    source.add_argument('--csv',type=Path,help='summarize a prior --time run')
    parser.add_argument('--trit281',action='store_true',help='check or time the 58-byte layout alone')
    parser.add_argument('--cross',action='append',default=[])
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--time',action='store_true',help='time conversion on this CPU and emit raw CSV')
    group.add_argument('--sanitize',action='store_true')
    opt=parser.parse_args()
    blocks=(58,) if opt.trit281 else (70,62)
    if opt.maya:
        run(opt.maya,opt.time,opt.sanitize,opt.cross,blocks)
    else:
        if opt.time or opt.sanitize or opt.cross:
            parser.error('source checks and timing require --maya')
        path=opt.csv or (DATA.with_name('maya-build282.csv') if opt.trit281 else DATA)
        with path.open(newline='') as stream:
            write(audit(parse(stream),blocks))


if __name__=='__main__':
    main()
