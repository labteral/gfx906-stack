#!/usr/bin/env python3
"""Compute equal-RAM crossover rates for larger IQ1_S records using singleton CPU visits."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_copies231 as c
from maya_cache_replay import require

DATA = c.DATA.with_name('maya-scales303-hits.csv')
SLOTS = c.DATA.with_name('maya-scales303-slots.csv')
INDEX = ('fold','blob','misses','hits')
PLACEMENT = ('fold','bytes','gb','full','mixed')
EXTRA = {(b,g):f'b{b}_{g}' for b,g in product((74,76),c.BUDGETS)}
ARMS = {(70,g):c.COLUMNS[g,'cpu'] for g in c.BUDGETS} | EXTRA
RATES = (125,150,200)
BANDS = ('1','2-6')


def replay(trace):
    """Emit counts only, without expert, layer, position or request identifiers."""
    headers, windows, _ = c.read_trace(trace.read_bytes())
    totals, placements = defaultdict(Counter), []
    for fold, start, end in c.FOLDS:
        profile = c.train(headers, windows, start)['cpu']
        view = {(b,g):c.choose(profile, g*10**9//(b*c.PROJECTION)) for b,g in EXTRA}
        hist = Counter()
        for layer, header in enumerate(headers):
            c.observe(header, layer, windows[layer], start, end, view=view, hist=hist)
        for (arm, band, blob, n, h), v in hist.items():
            if band in BANDS:
                totals[fold,blob,n,h][EXTRA[arm]] += v
        for arm, (_, counts) in sorted(view.items()):
            placements.append(dict(zip(PLACEMENT,(fold,*arm,*counts))))
    return [dict(zip(INDEX,k), **{col:row[col] for col in EXTRA.values()})
            for k,row in sorted(totals.items())], sorted(placements,key=lambda r:tuple(r.values()))


def public():
    return c.load(DATA,(*INDEX,*EXTRA.values())), c.load(SLOTS,PLACEMENT)


def audit(hist, placements):
    original = c.load(c.DATA,(*c.INDEX,*c.COLUMNS.values()))
    base, slots = c.audit(original, c.load(c.SLOTS,('fold','gb','policy','full','mixed')))
    counts = {(f,70,g):v for (f,g,p),v in slots.items() if p=='cpu'}
    for r in placements:
        key = f,b,g = r['fold'],r['bytes'],r['gb']
        pair = r['full'],r['mixed']
        require((b,g) in EXTRA and key not in counts and
                all(0<=v<=limit for v,limit in zip(pair,c.MAX_SLOTS)), 'invalid placement')
        require(0 < (3*pair[0]+2*pair[1])*c.PROJECTION*b <= g*10**9, 'RAM budget exceeded')
        counts[key] = pair
    require(set(counts)=={(f,*arm) for f,_,_ in c.FOLDS for arm in ARMS},'missing placement')

    totals = defaultdict(Counter)
    for r in original:
        if r['band'] in BANDS:
            row = totals[tuple(r[k] for k in INDEX)]
            for col in ('all',*(ARMS[70,g] for g in c.BUDGETS)):
                row[col] += r[col]
    allowed = {key[:-1] for key in totals}
    keys = [tuple(r[k] for k in INDEX) for r in hist]
    require(keys==sorted(set(keys)), 'unsorted or repeated bucket')
    for key,r in zip(keys,hist):
        _,blob,n,h = key
        require(key[:-1] in allowed and 1<=h<=c.timing(blob,n)[0]
                and any(r[col] for col in EXTRA.values()), 'impossible bucket')
        totals[key].update({col:r[col] for col in EXTRA.values()})
    tails = defaultdict(Counter)
    for key, row in sorted(totals.items(), reverse=True):
        f,blob,_,h = key
        tail = tails[key[:-1]]
        tail['all'] += row['all']
        for arm,col in ARMS.items():
            require((f,*arm) in counts and row[col]>=0 and
                    (not row[col] or h<=counts[f,*arm][int(blob==c.IQ2)]), 'invalid count')
            tail[col] += row[col]
            require(tail[col]<=tail['all'], 'more hits than singleton groups')
    return base, counts, totals


def required(curve, target):
    """Invert sum(visits * min(gap, work * fraction_saved)) exactly at the slope breaks."""
    slope = sum(work*v for gap,work,v in curve)
    intercept = 0
    for gap,work,v in sorted(curve,key=lambda t:Fraction(t[0],t[1])):
        if (target-intercept)*work <= gap*slope:
            cut = Fraction(target-intercept,slope)
            require(0<=cut<1,'no finite rate matches control')
            return 1/(1-cut)
        intercept += gap*v
        slope -= work*v
    raise ValueError('target exceeds available work')


def summaries(hist, placements):
    base, counts, totals = audit(hist, placements)
    for f,_,_ in c.FOLDS:
        elapsed = sum(c.timing(blob,n)[1]*v for (fold,band,blob,n),v in base.items()
                      if fold==f and band in BANDS)
        require(elapsed>0 and elapsed%c.UNIT==0, 'bad baseline')
        for g in c.BUDGETS:
            for size in (70,74,76):
                col = ARMS[size,g]
                full,mixed = counts[f,size,g]
                hits = projections = exposed = 0
                curve, saved = [], Counter()
                for (fold,blob,n,h),row in totals.items():
                    v = row[col]
                    if fold!=f or not v:
                        continue
                    gap = c.timing(blob,n)[2]
                    work = c.COSTS[c.IQ1][0]*c.UNIT*c.units(blob)*h//3
                    hits += v*h
                    projections += v*h*c.units(blob)
                    exposed += v*h*(gap>0)
                    curve.append((gap,work,v))
                    for rate in RATES:
                        saved[rate] += v*c.benefit(blob,n,h,rate)
                if size==70:
                    reference = saved
                delta = {r:100*(required(curve,reference[r])*100/r-1) for r in RATES}
                require(size!=70 or not any(delta.values()), 'inconsistent baseline')
                yield dict(fold=f,gb=g,block_bytes=size,full=full,mixed=mixed,
                           payload_bytes=(3*full+2*mixed)*c.PROJECTION*size,hits=hits,
                           cpu_later_hits=exposed,projections=projections,
                           extra_weight_bytes=projections*c.PROJECTION*(size-50),base_us=elapsed//c.UNIT,
                           **{f'saving_pct_{r}':f'{100*saved[r]/elapsed:.4f}' for r in RATES},
                           **{f'needed_pct_{r}':f'{float(delta[r]):.4f}' for r in RATES})


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='optional private route archive')
    parser.add_argument('--emit',choices=('hits','slots','budget'),default='budget')
    args = parser.parse_args()
    pair = replay(args.trace) if args.trace else public()
    budget = list(summaries(*pair))
    c.write(dict(hits=pair[0],slots=pair[1],budget=budget)[args.emit])


if __name__=='__main__':
    main()
