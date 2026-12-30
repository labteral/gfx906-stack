#!/usr/bin/env python3
"""Compare synthetic CPU call shapes with a fixed rank131 replay. Output aggregate counts only."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_balance229 as split
import maya_share253_counts as inputs
from maya_cache_replay import IQ1, IQ2, pulls, require
from maya_calls256 import COMMON, LAYOUTS

DATA = inputs.COUNTS.with_name('maya-fan270.csv')
KEY = ('fold','band','blob','layout')
FIELDS = ('visits','groups','picks','singletons','four_groups')
LEGACY = ('shared','distinct','mixed')
EXTRA = ('empty','other-single','other-multi')
BANDS = ('1','2-6')


def classify(groups, singles, totals):
    """Match up to renumbering of experts and input positions."""
    n = sum(singles.values())
    require(0 <= n <= groups and singles <= totals and all(1<=x<=6 for x in totals.values()),
            'invalid fanout')
    require(sum(totals.values()) >= n+2*(groups-n), 'invalid number of repeated picks')
    if groups == n:
        require(singles == totals, 'extra picks in singleton call')
        shape = ''.join(map(str,sorted(totals.values(), reverse=True)))
        if not shape:
            return 'empty'
        return {'4':'shared','1111':'distinct'}.get(shape,'fan-'+shape)
    if (groups == 4 and list(singles.values()) == [2] and
            sorted(totals.values()) == [1,2,3] and totals[next(iter(singles))] == 3):
        return 'mixed'
    return 'other-multi'


def replay(path):
    counts = defaultdict(Counter)
    development = Counter()

    def observe(fold, band, blob, groups, singles, totals):
        if band not in BANDS:
            return
        layout = classify(groups,singles,totals)
        if fold in ('dev1','dev2') and layout not in ('mixed','other-multi','empty'):
            development[''.join(map(str,sorted(singles.values(),reverse=True)))] += 1
        if layout not in LAYOUTS and layout not in EXTRA:
            layout = 'other-single'
        counts[fold,band,blob,layout].update(visits=1, groups=groups, picks=sum(totals.values()),
                                              singletons=sum(singles.values()), four_groups=int(groups==4))

    check = inputs.replay(path, observe)
    require(check == inputs.load(inputs.COUNTS,inputs.KEY+inputs.FANOUT), 'different input reuse')
    order = sorted(development,key=lambda x:(-development[x],x))
    require(tuple(order[:16]) == COMMON, 'unexpected development ranking')
    return [dict(zip(KEY,k),**{f:r[f] for f in FIELDS}) for k,r in sorted(counts.items())]


def load():
    with DATA.open(newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == KEY+FIELDS, 'unexpected columns')
        return [{k:v if k in ('fold','band','layout') else int(v) for k,v in row.items()} for row in reader]


def audit(rows):
    want = defaultdict(Counter)
    for r in split.load():
        if r['policy'] != 'control' or r['band'] not in BANDS:
            continue
        key = tuple(r[k] for k in KEY[:3])
        v, m = r['visits'], r['misses']
        g = m-pulls(r['blob'],m)
        want[key].update(visits=v,groups=v*g,picks=r['cpu_picks'],four_groups=v*int(g==4),empty=v*int(g==0))
    for r in inputs.load(inputs.COUNTS,inputs.KEY+inputs.FANOUT):
        if r['band'] in BANDS:
            want[tuple(r[k] for k in KEY[:3])]['singletons'] = sum(i*r[k] for i,k in enumerate(inputs.FANOUT,1))
    keys = [tuple(r[k] for k in KEY) for r in rows]
    require(keys == sorted(set(keys)), 'duplicated or unordered shapes')
    found = defaultdict(Counter)
    for r in rows:
        key = tuple(r[k] for k in KEY[:3])
        layout = r['layout']
        require(key in want and layout in (*LAYOUTS,*EXTRA), 'unknown group')
        v,g,p,n,f = [r[k] for k in FIELDS]
        width = 1 if r['band']=='1' else 6
        require(v>0 and 0<=f<=v and 0<=n<=g<=p<=6*width*v and p>=n+2*(g-n), 'invalid totals')
        if layout in LAYOUTS:
            positions,slots = LAYOUTS[layout]
            groups, single = (4,2) if layout=='mixed' else (slots,slots)
            require(positions<=width and (g,p,n,f)==(v*groups,v*slots,v*single,v*int(groups==4)),
                    'layout counts')
        elif layout == 'empty':
            require(g==p==n==f==0,'nonempty idle visit')
        elif layout == 'other-single':
            require(g==p==n and g>=v, 'invalid singleton bucket')
        else:
            require(g-n>=v and width>1, 'invalid multi-position bucket')
        found[key].update({k:r[k] for k in FIELDS})
        found[key]['empty'] += v*int(layout=='empty')
    require(found == want, 'different rank131 split or singleton counts')


def summary(rows):
    audit(rows)
    for fold,_,_ in inputs.FOLDS:
        for band in (*BANDS,'1-6'):
            for fmt,blobs in (('IQ1_S',(IQ1,)),('IQ2_XXS',(IQ2,)),('both',(IQ1,IQ2))):
                selected = [r for r in rows if r['fold']==fold and r['blob'] in blobs
                            and (band=='1-6' or r['band']==band) and r['layout']!='empty']

                def count(field, layouts=None):
                    return sum(r[field] for r in selected if layouts is None or r['layout'] in layouts)

                result = dict(fold=fold,widths=band,down=fmt,cpu_calls=count('visits'),groups=count('groups'),
                              picks=count('picks'),four_groups=count('four_groups'))
                for label, layouts in (('old',LEGACY),('common',('shared',*('fan-'+s for s in COMMON if s!='4'))),
                                       ('union',LAYOUTS)):
                    result[label+'_calls'] = count('visits',layouts)
                    result[label+'_groups'] = count('groups',layouts)
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,help='optional original private routing capture')
    parser.add_argument('--counts',action='store_true',help='write the anonymous histogram instead of the summary')
    args = parser.parse_args()
    rows = replay(args.trace) if args.trace else load()
    result = list(summary(rows))
    if args.trace and not args.counts:
        require(rows == load(),'call shape census changed')
    inputs.write(rows if args.counts else result)


if __name__=='__main__':
    main()
