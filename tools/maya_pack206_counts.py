#!/usr/bin/env python3
"""Check or reproduce the rank 131 DSpark stage and readback model, by task."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_calibration157 as history
import maya_bonus166_counts as bonus
from maya_cache_replay import require

DATA = history.OUT.with_name('maya-pack206.csv')
FIELDS = ('task','made','offered','rounds','full_prefix','stages','original_calls','packed_calls',
          'original_bytes','packed_min_bytes','packed_max_bytes')


def selected(paths):
    # Validate all span counts and the 50 public score bins before filtering.
    history.check([c for task,p in zip(history.TASKS,paths,strict=True) for c in history.extract(task,p)])
    for task,path in zip(history.TASKS,paths,strict=True):
        spans,requests,*_ = history.totals(task)
        with path.open(encoding='ascii',newline='') as stream:
            rows = csv.reader(stream,delimiter='\t',quoting=csv.QUOTE_NONE)
            require(next(rows)==history.HEADER,'round header')
            for tag,_,source,m,v,k,scores in rows:
                if tag=='r1' or source!='dspark' or int(spans[int(tag[1:])-2]['request']) not in requests:
                    continue
                yield task,int(m),int(v),int(k),[int(s.replace('.','')) for s in scores.split(',')]


def row(task,m,v,n,full):
    require(task in history.TASKS and m in (2,5) and 0<=v<=m and 0<=full<=n and n>0,'shape')
    stages = n*(2 if m==2 else 3)
    # With a two-ID cut, the model may have room for two or three confidence values.
    return dict(zip(FIELDS,(task,m,v,n,full,stages,2*stages,stages,44*stages,8*m*n,4*(m+min(m+1,5))*n)))


def extract(paths):
    counts,complete = Counter(),Counter()
    for task,m,v,k,_ in selected(paths):
        counts[task,m,v] += 1
        complete[task,m,v] += int(v==k and v>0)
    return [row(*key,n,complete[key]) for key,n in sorted(counts.items())]


def read():
    with DATA.open(newline='') as f:
        reader = csv.DictReader(f,strict=True)
        require(tuple(reader.fieldnames)==FIELDS,'unexpected fields')
        return [{k:v if k=='task' else int(v) for k,v in r.items()} for r in reader]


def check(rows):
    by_task = {t:Counter() for t in history.TASKS}
    shapes = [(t,2 if v<=2 else 5,v) for t in history.TASKS for v in range(6)]
    require([(r['task'],r['made'],r['offered']) for r in rows]==shapes,'missing or repeated row')
    prior = {(b['task'],b['width']-1):b for b in bonus.audit(bonus.read())}
    for r in rows:
        t,m,v,n,f = (r[key] for key in FIELDS[:5])
        require(r==row(t,m,v,n,f),'count or byte mismatch')
        if v:
            old = prior[t,v]
            require((f,n-f)==(old['dspark_full'],old['dspark_rejected']),'prefix mismatch')
        else:
            require(f==0 and n=={'A1':9,'B1':10}[t],'zero offers')
        by_task[t].update({k:r[k] for k in FIELDS[3:]})
    return by_task


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--rounds',type=Path,nargs=2,metavar=('A1','B1'))
    parser.add_argument('--emit',action='store_true')
    args = parser.parse_args()
    require(not args.emit or args.rounds,'--emit needs --rounds')
    rows = extract(args.rounds) if args.rounds else read()
    totals = check(rows)
    if args.emit:
        writer = csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:
        require(rows==read(),'private replay drift')
    for t,counts in totals.items():
        print('PASS ',t,dict(counts),file=sys.stderr)
