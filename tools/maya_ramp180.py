#!/usr/bin/env python3
"""Contrast fixed and growing speculative lookup limits without serving a model."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import maya_anchor135 as baseline
from maya_cache_replay import require

DATA = baseline.OUT.with_name('maya-ramp180.csv')
MODES = ('control','anchor')
SELECTORS = ('match','policy')
CAPS = {7:'8',11:'12',15:'16',0:'grow'}
KEYS = ('group','fallback','selector','mode','limit')
METRICS = (*baseline.METRICS,'units20')
MEASURES = ('files',*METRICS,'rows','lower','higher')


def aggregate(samples):
    cells = defaultdict(list)
    for group,step,cap,selector,mode,*measures in samples:
        require(len(measures) == len(METRICS), 'incomplete sample')
        cells[group,step,selector,mode,CAPS[cap]].append(dict(zip(METRICS,measures)))
    rows = []
    for key,group in sorted(cells.items()):
        ref = cells[(*key[:4],'16')]
        totals = Counter()
        for case,base in zip(group,ref,strict=True):
            require(case['tokens'] == base['tokens'], 'mismatched target lengths')
            totals.update(case)
            totals['files'] += 1
            totals['lower'] += case['units20'] < base['units20']
            totals['higher'] += case['units20'] > base['units20']
        totals['rows'] = totals['tokens'] + totals['offered'] - totals['kept']
        rows.append(dict(zip(KEYS,key), **{k:totals[k] for k in MEASURES}))
    return rows


def read():
    return [{k:int(v) if k in MEASURES or k == 'fallback' else v for k,v in row.items()}
            for row in baseline.read(DATA)]


def check(rows, private=True):
    counts = {'continuation':95,'substitution':95}
    if private:
        counts['B1-file'] = 1
    refs = {(r['group'],int(r['fallback']),r['mode'],str(int(r['cap'])+1)): r
            for r in baseline.read(baseline.OUT)}
    expected = {(g,s,q,m,c) for g in counts for s in (1,3,5) for q in SELECTORS
                for m in MODES for c in CAPS.values()}
    cells = {}
    for r in rows:
        key = tuple(r[k] for k in KEYS)
        g,s,q,m,c = key
        require(set(r) == set(KEYS+MEASURES) and key in expected and key not in cells, 'duplicate or invalid cell')
        require(all(type(r[k]) is int and r[k] >= 0 for k in MEASURES), 'negative or missing count')
        require(r['files'] == counts[g] and r['lower']+r['higher'] <= counts[g], 'invalid file count')
        ref = refs[g,s,m,'16']
        require(r['tokens'] == int(ref['tokens']), 'target coverage')
        if q == 'match' and c in ('8','16'):
            ref = refs[g,s,m,c]
            require(all(r[k] == int(ref[k]) for k in baseline.METRICS), 'fixed reference drift')
        tokens,rounds,lookups,offered,kept,recovered,units = [r[k] for k in METRICS]
        cap = int(c)-1 if c != 'grow' else 15
        require(0 <= kept <= offered <= cap*lookups and lookups <= rounds <= tokens, 'proposal counts')
        require(lookups <= offered and rounds+kept <= tokens <= lookups+kept+s*(rounds-lookups), 'commits')
        require(recovered <= rounds and (m == 'anchor' or not recovered), 'source recoveries')
        require(r['rows'] == tokens+offered-kept and 20*rounds <= units <= 128*rounds, 'row or cost accounting')
        # kShape has a marginal cost between six and eight 1/20 units per extra row.
        extra = r['rows']-rounds
        require(6*extra <= units-20*rounds <= 8*extra, 'impossible prior cost')
        cells[key] = r
    require(set(cells) == expected, 'missing replay cases')
    for (g,s,q,m,c),r in cells.items():
        ref = cells[g,s,q,m,'16']
        diff = r['units20']-ref['units20']
        require(c != '16' or not (r['lower'] or r['higher']), 'reference drift')
        require((r['lower'] or diff >= 0) and (r['higher'] or diff <= 0), 'file direction')
        require((not r['higher'] or r['lower'] or diff > 0) and
                (not r['lower'] or r['higher'] or diff < 0), 'inconsistent ties')
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path)
    parser.add_argument('--tokenizer',type=Path)
    parser.add_argument('--session',type=Path)
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--emit',action='store_true')
    args = parser.parse_args()
    require(bool(args.maya) == bool(args.tokenizer), 'provide both --maya and --tokenizer')
    require(args.maya or not (args.sanitize or args.session or args.emit), 'missing replay inputs')
    if args.maya:
        rows = aggregate(baseline.build(args.maya,args.tokenizer,args.session,args.sanitize,ramp=True))
        check(rows,bool(args.session))
        if args.emit:
            baseline.emit(rows)
            return
        stored = [r for r in read() if args.session or r['group'] != 'B1-file']
        require(stored == rows, 'replay changed')
    cells = check(read())
    for name in ('B1-file','substitution','continuation'):
        for mode in MODES:
            a,b = (cells[name,3,'policy',mode,cap] for cap in ('16','grow'))
            print(name,mode,'rounds',a['rounds'],b['rounds'],'rows',a['rows'],b['rows'],
                  'prior delta %',round(100*(b['units20']/a['units20']-1),2))


if __name__ == '__main__':
    main()
