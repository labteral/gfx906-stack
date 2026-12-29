#!/usr/bin/env python3
"""Replay CPU assignment multiplicities or check the public aggregate without a trace."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_pair179_counts as paired
import maya_ready169 as ready
from maya_cache_replay import read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import LAYERS_CSV, fixed_order, load
from maya_retention import CUT
from maya_reuse import FORMATS

DATA = paired.DATA.with_name('maya-sum204.csv')
GROUPS = tuple('picks'+str(i) for i in range(1,7))
FIELDS = ('width','down','visits','batches','slots',*GROUPS,'original','fused','buffer_bytes')


def add(cell, width, picks, cpu):
    require(len(picks)==width*6 and len(cpu)==len(set(cpu)),'unexpected row or candidate length')
    positions = [0]*width
    selected = set(cpu)
    for i,e in enumerate(picks):
        if e in selected:
            positions[i//6] += 1
    n = len(cpu)
    require(7<=n<=6*width and sum(positions)==n,'expected one row per CPU expert')
    cell['batches'] += 1
    cell['slots'] += n
    for cnt in positions:
        if cnt:
            cell[GROUPS[cnt-1]] += 1
    cell['original'] += 80*n
    cell['fused'] += 80*sum(x>0 for x in positions)
    cell['buffer_bytes'] += n*5120*4*2


def replay(data):
    headers, windows, _ = read_trace(data,ordered=True)
    cells,hist = defaultdict(Counter),defaultdict(Counter)
    refs = {r['layer']:r for r in load(LAYERS_CSV) if r['policy']=='rank131'}

    class Positions(ready.Ready):
        def score(self,candidates,planned):
            super().score(candidates,planned)
            width,counts,_ = self.windows[self.t]
            if not 2<=width<=6:
                return
            cell = cells[width,FORMATS[self.blob]]
            cell['visits'] += 1
            cpu = candidates[planned:]
            if len(cpu)>=7 and all(counts[e]==1 for e in cpu):
                add(cell,width,self.source[self.t][1],cpu)

    for i,initial in enumerate(headers):
        group = [(w,Counter(row),m) for w,row,m in windows[i]]
        table = fixed_order(group[:CUT],group[CUT:])

        def rank(t,e,f,last=None):
            return table[t][e]+512*f

        probe = Positions(group[CUT:],size(i),hist)
        probe.source = windows[i][CUT:]
        h,p,a = replay_layer(initial,group[CUT:],size(i),'lfu',32,True,
                              probe=probe,retention=rank,promote=rank)
        rows,host,link,cpu = map(sum,zip(*probe.groups.values()))
        require((host,link)==(h,p) and (len(initial)-1,rows,h,p,a,cpu)==
                tuple(refs[i][k] for k in ('slots','rows','host','pulls','admissions','cpu_picks')),
                'rank131 replay drift')
    return [dict(width=w,down=down,**{k:c[k] for k in FIELDS[2:]}) for (w,down),c in sorted(cells.items())]


def read():
    with DATA.open() as stream:
        return [{k:v if k=='down' else int(v) for k,v in row.items()} for row in csv.DictReader(stream)]


def check(rows):
    prior = paired.read()
    paired.check(prior)
    base = [r for r in prior if 2<=r['width']<=6]
    totals = Counter()
    for r,b in zip(rows,base,strict=True):
        require(tuple(r)==FIELDS and all(type(v) is int and v>=0 for k,v in r.items() if k!='down'),'row')
        require((r['width'],r['down'],r['visits'],r['batches'],r['slots'])==
                tuple(b[k] for k in ('width','down','visits','singleton_seven','experts')),'eligibility')
        groups = sum(r[k] for k in GROUPS)
        require(2*r['batches']<=groups<=r['width']*r['batches'] and
                sum(i*r[k] for i,k in enumerate(GROUPS,1))==r['slots'],'position occupancy')
        require(r['original']==80*r['slots'] and r['fused']==80*groups and
                r['buffer_bytes']==r['slots']*40960,'arithmetic')
        totals.update({k:r[k] for k in FIELDS[2:]})
    return totals


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--trace',type=Path)
    ap.add_argument('--emit',action='store_true')
    opt = ap.parse_args()
    require(not opt.emit or opt.trace,'--emit requires --trace')
    rows = replay(opt.trace.read_bytes()) if opt.trace else read()
    totals = check(rows)
    if opt.emit:
        writer = csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:
        require(rows==read(),'unexpected group counts')
    print('PASS ',dict(totals),file=sys.stderr)
