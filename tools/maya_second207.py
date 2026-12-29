#!/usr/bin/env python3
"""Measure the scope of offering a second already-computed DSpark proposal."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import require
import maya_pack206_counts as archive

DATA = archive.DATA.with_name('maya-second207.csv')
CUTS = (25,30,35,40,45)
KEYS = [(t,p) for t in ('A1','B1') for p in CUTS]
FIELDS = ('task','product_pct','attempts','reached','uncertain','uncertain_reached',
          'tokens','extra_pct','zero_cost_tps','max_added_ms_per_attempt','still_needed_s_at30')


def eligible(a,b,pct):
    # The original logger writes four decimals. Keep the 0.5 individual floor.
    return a>=5000 and b>=5000 and a*b>=pct*1_000_000


def uncertain(a,b,pct):
    # Bounds are in half units of 0.0001. Add a conservative 1e-7 around
    # the product test for binary32 multiplication and threshold rounding.
    cut = pct*4_000_000
    low = a>5000 and b>5000 and (2*a-1)*(2*b-1)>=cut+40
    high = a>=5000 and b>=5000 and (2*a+1)*(2*b+1)>=cut-40
    return high and not low


def populations():
    result = {}
    for task in ('A1','B1'):
        _,_,n,elapsed,_ = archive.history.totals(task)
        ledger, = [r for r in archive.history.read('maya-rounds142.csv',task)
                   if r['run']=='131' and r['arm']=='solo' and r['turn']=='0']
        require(ledger['quality']=='pass' and int(ledger['tokens'])==n
                and f'{n/elapsed:.6f}'==ledger['engine_tps'],'session drift')
        result[task] = (n,elapsed)
    return result


def row(t,p,attempts,reached,ambiguous,ambiguous_reached,pop):
    n,elapsed = pop[t]
    require(0<=reached<=attempts and attempts>0 and 0<=ambiguous_reached<=ambiguous,'bad counts')
    return dict(zip(FIELDS,(t,p,attempts,reached,ambiguous,ambiguous_reached,n,
                           f'{100*reached/n:.3f}',f'{(n+reached)/elapsed:.3f}',
                           f'{1000*elapsed*reached/(attempts*n):.3f}',f'{elapsed-(n+reached)/30:.3f}')))


def extract(paths):
    pop = populations()
    cells = {key:Counter() for key in KEYS}
    seen,full = Counter(),Counter()
    for task,made,offered,k,scores in archive.selected(paths):
        if offered!=1:
            continue
        require(made==2 and len(scores)==2,'single-offer shape')
        a,b = scores
        require(5000<=a<=10000 and 0<=b<=10000 and a*b<50_000_000,'baseline product')
        seen[task] += 1
        full[task] += k
        for p in CUTS:
            c = cells[task,p]
            if eligible(a,b,p):
                c['try'] += 1
                c['reached'] += k
            if uncertain(a,b,p):
                c['uncertain'] += 1
                c['uncertain_reached'] += k
    for r in archive.read():
        if r['offered']==1:
            t = r['task']
            require((seen[t],full[t])==(r['rounds'],r['full_prefix']),'prefix mismatch')
    return [row(t,p,c['try'],c['reached'],c['uncertain'],c['uncertain_reached'],pop)
            for (t,p),c in cells.items()]


def read():
    with DATA.open(newline='') as stream:
        r = csv.DictReader(stream,strict=True)
        require(tuple(r.fieldnames)==FIELDS,'wrong columns')
        return [{k:int(v) if k in FIELDS[1:7] else v for k,v in x.items()} for x in r]


def check(rows):
    prior = archive.read()
    archive.check(prior)
    prev = {r['task']:(r['rounds'],r['full_prefix']) for r in prior if r['offered']==1}
    pop = populations()
    require([(r['task'],r['product_pct']) for r in rows]==KEYS,'missing or repeated cut')
    for r in rows:
        t,p,n,k,u,v = (r[key] for key in FIELDS[:6])
        old,hits = prev[t]
        require(k<=hits and n-k<=old-hits and r==row(t,p,n,k,u,v,pop),'inconsistent nested counts or rates')
        prev[t] = n,k


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--rounds',type=Path,nargs=2,metavar=('A1','B1'))
    ap.add_argument('--emit',action='store_true')
    args = ap.parse_args()
    require(not args.emit or args.rounds,'--emit needs local round tables')
    rows = extract(args.rounds) if args.rounds else read()
    check(rows)
    if args.emit:
        w = csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    else:
        require(rows==read(),'unexpected proposal counts')
        print('PASS  two independent task ledgers and five conditional second-proposal cuts')
