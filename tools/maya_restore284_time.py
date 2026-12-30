#!/usr/bin/env python3
"""Read one completed restore284 run. Never start the probe or access a GPU."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import math
from pathlib import Path
import re
from statistics import median
import sys
sys.dont_write_bytecode=True
import maya_replace249 as replay
from maya_cache_replay import IQ1, IQ2, require
from maya_policy_replay import write

FIELDS=('lds','matrices','round','arm','visits','elapsed_ms')
BASE=replay.DATA.with_name('maya-replace283.csv')


def read(lines,log):
    reader=csv.DictReader(lines)
    require(tuple(reader.fieldnames or ())==FIELDS,'wrong timing columns')
    rows=list(reader)
    require(len(rows)==54,'incomplete timing run')
    mode=rows[0]['lds']
    require(mode in ('0','1','2'),'wrong table placement')
    expect=[f'PASS  restore284 HIP lds={mode} matrices={count} bytes={count*46080*50}' for count in (3,2)]
    expect+=['PASS  restore284 4194304 index pairs, 230400 interleaved records, 11520000 bytes, 4 negative controls']
    require(log.splitlines()==expect,'missing final parity, mixed runs or runtime diagnostic')
    result={}
    for i,blob in enumerate((IQ1,IQ2)):
        values=[]
        for j,r in enumerate(rows[27*i:27*i+27]):
            require(None not in r and tuple(r[k] for k in FIELDS[:-1])==
                    (mode,str(3-i),str(j//3+1),str(j%3),'8'),'unexpected trial order')
            s=r['elapsed_ms']
            require(s and re.fullmatch(r'[0-9]{1,6}\.[0-9]{6}',s) and Fraction(s)>0,'invalid duration')
            values.append(Fraction(s)*1000/8)
        triples=list(zip(values[::3],values[1::3],values[2::3]))
        controls=[min(a,c) for a,b,c in triples]
        deltas=[b-min(a,c) for a,b,c in triples]
        drift=max(abs(a-c)/min(a,c) for a,b,c in triples)
        result[blob]=(median(controls),median(values[1::3]),median(deltas),drift)
    return int(mode),result


def estimates(mode,stats):
    rows=replay.load(BASE,replay.KEYS+tuple(replay.COLUMNS.values()))
    slots=replay.load(BASE.with_name('maya-replace283-slots.csv'),replay.SETTINGS)
    base,_=replay.audit(rows,slots,58)
    # The measured increment already includes the larger payload. Use it
    # instead of the link surcharge. Do not credit a negative increment.
    cost={blob:max(0,math.ceil(r[2]*replay.UNIT)) for blob,r in stats.items()}
    fields={}
    for blob,kind in ((IQ1,'full'),(IQ2,'mixed')):
        for k,value in zip(('control_us','restore_us','extra_us','max_control_drift_pct'),stats[blob]):
            fields[kind+'_'+k]=f'{float(value*(100 if k.endswith("pct") else 1)):.4f}'
    groups=Counter()
    for r in rows:
        key=tuple(r[k] for k in replay.KEYS)
        groups[key]+=r['priced_4']
    for fold,_,_ in replay.FOLDS:
        for widths,bands in (('1-6',replay.BANDS[:2]),('1-16',replay.BANDS)):
            total=sum(v*replay.timing(blob,n)[1]*(replay.UNIT//replay.BASE_UNIT)
                      for (f,b,blob,n),v in base.items() if f==fold and b in bands)
            for rate in (100,125):
                part=0
                for (f,b,blob,n,h,x),v in groups.items():
                    if v and f==fold and b in bands:
                        saved,room=replay.terms(blob,n,h,0,rate,58)
                        part+=v*min(saved,room-x*cost[blob])
                yield dict(lds=mode,**fields,fold=fold,widths=widths,gb=4,cpu_rate_pct=rate,
                           modeled_saving_pct=f'{100*part/total:.4f}')


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('csv',type=Path)
    parser.add_argument('log',type=Path)
    opt=parser.parse_args()
    with opt.csv.open(newline='') as f:
        write(list(estimates(*read(f,opt.log.read_text()))))


if __name__=='__main__':
    main()
