#!/usr/bin/env python3
"""Replay a limit on simultaneous CPU copy reads while the GPU pulls from the same RAM."""
import argparse
from collections import Counter
from functools import lru_cache
import sys

sys.dont_write_bytecode = True
import maya_copies231 as c
import maya_scale_budget303 as budget
from maya_cache_replay import require

RATES = (100,125,150,200)
BANDWIDTH = (32000,36000,40000,48000,56000,76800)
FORMATS = (58,70,76)
REFERENCE = (40000,150)
DATA = c.DATA.with_name('maya-cap304.csv')


@lru_cache(None)
def terms(blob, n):
    require(blob in c.COSTS and 0<=n<=36,'unsupported visit')
    cpu, wall, gap = c.timing(blob,n)
    tail = (n-cpu)*c.UNIT*c.COSTS[blob][-1]
    return cpu, wall-tail, gap, tail


def elapsed(blob,n,k,size,mbps,rate):
    """Integer price in bytes times UNIT, including the GPU tail after both paths."""
    cpu, span, gap, tail = terms(blob,n)
    require(0<=k<=cpu and rate in RATES and size in FORMATS and 0<mbps<=10**6,'bad traffic scenario')
    extra = k*(size-50)*c.units(blob)*c.PROJECTION
    saved = c.benefit(blob,n,k,rate) if rate>100 else 0
    return max((span-saved)*mbps,(n*blob+extra)*c.UNIT)+tail*mbps


@lru_cache(None)
def limit(blob,n,size,mbps,rate):
    # The minimum of the convex cost for k=0..cpu can be clipped to the actual hit count.
    return min(range(terms(blob,n)[0]+1),key=lambda k:elapsed(blob,n,k,size,mbps,rate))


def counts():
    base, _, totals = budget.audit(*budget.public())
    tag = 'maya-trit281'
    hist = c.load(c.DATA.with_name(tag+'-copies.csv'),(*c.INDEX,*c.COLUMNS.values()))
    slots = c.load(c.SLOTS.with_name(tag+'-slots.csv'),('fold','gb','policy','full','mixed'))
    require(c.audit(hist,slots,58)[0]==base,'control mismatch')
    for r in hist:
        if r['band'] in budget.BANDS:
            bucket = totals[tuple(r[k] for k in budget.INDEX)]
            for g in c.BUDGETS:
                bucket[f'b58_{g}'] += r[c.COLUMNS[g,'cpu']]
    visits = Counter()
    for (f,w,blob,n),v in base.items():
        if w in budget.BANDS:
            visits[f,blob,n] += v
    def cases(fold,gb,size):
        col = c.COLUMNS[gb,'cpu'] if size==70 else f'b{size}_{gb}'
        return [(blob,n,h,row[col]) for (f,blob,n,h),row in totals.items() if f==fold and row[col]]
    return visits,cases


def scenario(visits,rows,fold,gb,size,mbps,rate,plan):
    profile, assumed = plan
    base = sum(v*elapsed(blob,n,0,size,mbps,rate)
               for (f,blob,n),v in visits.items() if f==fold)
    require(base>0,'empty control')
    gain = clipped = chosen = hits = traffic = kept = affected = 0
    for blob,n,h,v in rows:
        k = min(h,limit(blob,n,size,profile,assumed))
        orig = elapsed(blob,n,0,size,mbps,rate)
        all_hits = elapsed(blob,n,h,size,mbps,rate)
        limited = elapsed(blob,n,k,size,mbps,rate)
        if plan==(mbps,rate):
            require(limited<=min(orig,all_hits),'dominated selection')
        extra = (size-50)*c.units(blob)*c.PROJECTION
        gain += v*(orig-all_hits)
        clipped += v*(orig-limited)
        affected += v*(limited>orig)
        hits += v*h
        chosen += v*k
        traffic += v*h*extra
        kept += v*k*extra
    return dict(fold=fold,gb=gb,block_bytes=size,mbps=mbps,rate_pct=rate,
                plan_mbps=profile,plan_rate_pct=assumed,hits=hits,used=chosen,
                extra_bytes=traffic,used_extra_bytes=kept,
                base_us=f'{base/(c.UNIT*mbps):.3f}',always_pct=f'{100*gain/base:.4f}',
                limited_pct=f'{100*clipped/base:.4f}',regressed_visits=affected)


def summaries():
    visits,cases = counts()
    for fold,_,_ in c.FOLDS:
        for gb in c.BUDGETS:
            for size in FORMATS:
                rows = cases(fold,gb,size)
                for mbps in BANDWIDTH:
                    yield scenario(visits,rows,fold,gb,size,mbps,150,(mbps,150))
                    if size==70:
                        for rate in RATES:
                            if (mbps,rate)!=REFERENCE:
                                yield scenario(visits,rows,fold,gb,size,mbps,rate,REFERENCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--mbps',type=int,help='decimal MB/s available for expert payloads')
    parser.add_argument('--rate-pct',type=int,choices=RATES)
    args = parser.parse_args()
    require((args.mbps is None)==(args.rate_pct is None),'supply both parameters')
    if args.mbps is None:
        c.write(list(summaries()))
    else:
        visits,cases = counts()
        c.write([scenario(visits,cases(f,g,b),f,g,b,args.mbps,args.rate_pct,(args.mbps,args.rate_pct))
                 for f,_,_ in c.FOLDS for g in c.BUDGETS for b in FORMATS])


if __name__=='__main__':
    main()
