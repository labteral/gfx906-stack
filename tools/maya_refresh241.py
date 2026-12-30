#!/usr/bin/env python3
"""How much visible conversion time can periodic CPU copy replacement afford?"""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_copies231 import DATA as COPIES, PROJECTION, UNIT, choose, train, units, timing, benefit

DATA = COPIES.with_name('maya-refresh241.csv')
BUDGETS = (1,4,12)
LAYOUTS = (62,70)
# Interval in completed windows of width 1 to 6, minimum advantage, source.
POLICIES = {
    'static': (0,0,'fixed'),
    'last32': (32,0,'last'), 'last128': (128,0,'last'), 'last512': (512,0,'last'),
    'plus4': (128,4,'last'), 'plus8': (128,8,'last'), 'plus16': (128,16,'last'),
    'since_start': (128,0,'total'), 'since_plus8': (128,8,'total'),
    'future128': (128,0,'future'),
}
RATES = (125,150,200)
KEYS = ('fold','block','gb','policy')
FIELDS = ('visits','singles','hits','projections','added_full','added_mixed',
          'unused','once','uses_new','gained','lost','base_us','save125','save150','save200')


class Capture:
    def __init__(self,layer,group,visits):
        self.layer,self.group,self.visits = layer,group,visits

    def begin(self,t,width,capacity):
        return capacity,()

    def land(self,t,cache,past,candidates,planned,selected,displaced):
        width,counts,_ = self.group[t]
        if width<=6:
            keys = tuple(self.layer*384+e for e in candidates[planned:] if counts[e]==1)
            self.visits[t].append((size(self.layer),len(candidates),keys))


def collect(headers,windows,start,end):
    visits = [[] for _ in range(end-start)]
    for layer,header in enumerate(headers):
        group = windows[layer][start:end]
        table = fixed_order(windows[layer][:start],group)
        def rank(t,e,f,last=None):
            return table[t][e]+512*f
        replay_layer(header,group,size(layer),'lfu',32,True,retention=rank,promote=rank,
                     layout=Capture(layer,group,visits))
    require(all(len(v) in (0,LAYERS) for v in visits),'incomplete windows')
    return [v for v in visits if v]


def changes(active,scores,margin):
    """Match challengers to the least-used incumbents of the same size."""
    for blob in (IQ1,IQ2):
        incumbents = sorted((scores.get(e,0),e) for e in active if size(e//384)==blob)
        challengers = sorted((-v,e) for e,v in scores.items() if e not in active and size(e//384)==blob)
        for (old,a),(neg,b) in zip(incumbents,challengers):
            if -neg<=old+margin:
                break
            yield a,b


@lru_cache(None)
def savings(blob,n,h):
    return tuple(benefit(blob,n,h,r) for r in RATES)


def run(windows,initial,policy):
    span,margin,source = POLICIES[policy]
    active = set(initial)
    additions = Counter()
    # Each entry represents one conversion, including a return to a previous key.
    live,uses = {},[]
    visits = singles = hits = matrices = gained = lost = elapsed = 0
    saved = [0]*len(RATES)
    scores = Counter()
    for i,window in enumerate(windows):
        if span and i%span==0 and (i or source=='future'):
            if source=='future':
                # Deliberately noncausal reference. Never use as a predictor.
                scores = Counter(e for w in windows[i:i+span] for _,_,keys in w for e in keys)
            swaps = list(changes(active,scores,margin))
            for a,b in swaps:
                active.remove(a)
                live.pop(a,None)
                active.add(b)
                live[b] = len(uses)
                uses.append(0)
                additions[size(b//384)] += 1
            if source=='last':
                scores.clear()
        for blob,n,keys in window:
            visits += 1
            singles += len(keys)
            elapsed += timing(blob,n)[1]
            h = 0
            for e in keys:
                if e in active:
                    h += 1
                    gained += e not in initial
                    if e in live:
                        uses[live[e]] += 1
                elif e in initial:
                    lost += 1
                if source in ('last','total'):
                    scores[e] += 1
            hits += h
            matrices += h*units(blob)
            if h:
                for j,value in enumerate(savings(blob,n,h)):
                    saved[j] += value
    require(len(active)==len(initial) and elapsed%UNIT==0,'changed budget or time unit')
    return (visits,singles,hits,matrices,additions[IQ1],additions[IQ2],uses.count(0),uses.count(1),
            sum(uses),gained,lost,elapsed//UNIT,*saved)


def replay(trace):
    headers,windows,_ = read_trace(trace.read_bytes())
    rows = []
    for fold,start,end in FOLDS:
        profile = train(headers,windows,start)['cpu']
        visits = collect(headers,windows,start,end)
        for block,gb in product(LAYOUTS,BUDGETS):
            chosen,_ = choose(profile,gb*10**9//(block*PROJECTION))
            initial = frozenset(layer*384+e for layer,e in chosen)
            for policy in sorted(POLICIES):
                values = run(visits,initial,policy)
                rows.append(dict(zip(KEYS+FIELDS,(fold,block,gb,policy,*values))))
        print(fold,'copy turnover complete',file=sys.stderr,flush=True)
    return rows


def load(path=DATA):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ())==KEYS+FIELDS,'unexpected columns')
        return [{k:v if k in ('fold','policy') else int(v) for k,v in r.items()} for r in reader]


def audit(rows):
    from maya_choice240 import controls
    keys = [tuple(r[k] for k in KEYS) for r in rows]
    require(keys==sorted(product((f for f,_,_ in FOLDS),LAYOUTS,BUDGETS,POLICIES)),
            'incomplete, duplicated or unsorted comparison')
    refs = controls()
    lookup = dict(zip(keys,rows))
    slots = {}
    for block,name in [(62,'pack237'),(70,'copies231')]:
        with DATA.with_name(f'maya-{name}-slots.csv').open(newline='') as stream:
            for r in csv.DictReader(stream):
                if r['policy']=='cpu':
                    slots[r['fold'],block,int(r['gb'])] = int(r['full']),int(r['mixed'])
    for f,block,gb in product((f for f,_,_ in FOLDS),LAYOUTS,BUDGETS):
        group = [(blob,refs[f,block,gb,b,blob]) for blob,b in product((IQ1,IQ2),('1','2-6'))]
        fixed = lookup[f,block,gb,'static']
        for k in ('visits','singles','hits'):
            require(fixed[k]==sum(c[k] for _,c in group),'changed fixed coverage')
        require(fixed['projections']==sum(units(blob)*c['hits'] for blob,c in group),'fixed matrix count')
        base = fixed['base_us']
        require(base*UNIT==sum(c['cost_100'] for _,c in group),'changed original split cost')
        for rate in RATES:
            require(base*UNIT-fixed[f'save{rate}']==sum(c[f'cost_{rate}'] for _,c in group),'fixed savings')
        for p,(span,margin,source) in POLICIES.items():
            r = lookup[f,block,gb,p]
            visits,singles,h,m,full,mixed,zero,once,new,gained,lost,us,a,b,c = (r[k] for k in FIELDS)
            require((visits,singles,us)==(fixed['visits'],fixed['singles'],base) and
                    visits%LAYERS==0 and 0<=h<=singles and 2*h<=m<=3*h,'changed workload')
            rounds = (visits//LAYERS-1)//span+int(source=='future') if span else 0
            x,y = slots[f,block,gb]
            require(0<=full<=rounds*x and 0<=mixed<=rounds*y,'replacement count exceeds slots')
            num = full+mixed
            require(0<=zero<=num and 0<=once<=num-zero and once+2*(num-zero-once)<=new<=h and
                    (new==once or num>zero+once),'impossible reuse')
            require(0<=gained<=min(new,singles-fixed['hits']) and 0<=lost<=fixed['hits'] and
                    h==fixed['hits']+gained-lost,'unbalanced hits')
            require(0<=a<=b<=c<=us*UNIT,'invalid cost')
            for rate in RATES:
                require(3*rate*r[f'save{rate}']<=265*m*UNIT*(rate-100),'excessive savings')
            if not num:
                require(all(r[k]==fixed[k] for k in FIELDS),'changed without replacement')
            if span in (0,128,512):
                require(h<=lookup[f,block,gb,'future128']['hits'],'clairvoyant coverage exceeded')
    return lookup


def summaries(rows):
    lookup = audit(rows)
    for (f,block,gb,p),r in lookup.items():
        fixed = lookup[f,block,gb,'static']
        m = 3*r['added_full']+2*r['added_mixed']
        delta = {rate:r[f'save{rate}']-fixed[f'save{rate}'] for rate in RATES}
        # Signed cost allowance normalized to three projections per conversion.
        limits = {f'limit_us_{rate}':f'{3*v/(m*UNIT):.3f}' if m else '' for rate,v in delta.items()}
        yield dict(fold=f,block=block,gb=gb,policy=p,hits=r['hits'],net_hits=r['hits']-fixed['hits'],
                   builds=r['added_full']+r['added_mixed'],unused=r['unused'],once=r['once'],
                   uses_new=r['uses_new'],build_bytes=m*PROJECTION*(50+block),
                   extra_read_bytes=(r['projections']-fixed['projections'])*PROJECTION*(block-50),
                   gross_ms_125=f'{delta[125]/(1000*UNIT):.3f}',
                   gross_pct_125=f"{100*delta[125]/(UNIT*r['base_us']):.4f}",**limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='verify counts with the original private capture')
    opt = parser.parse_args()
    rows = load()
    if opt.trace:
        require(replay(opt.trace)==rows,'changed copy history')
    write(list(summaries(rows)))


if __name__=='__main__':
    main()
