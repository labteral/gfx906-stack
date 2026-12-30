#!/usr/bin/env python3
"""Replay CPU copies with a transfer plan priced at a fixed hypothetical 1.25x.

The route archive stays private. Publish counts and integer cost sums by time
interval, copy size, budget, policy, window width and down-projection format.
"""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_ring217 import band, BANDS
from maya_balance229 import parts, load as reference
from maya_copies231 import DATA as COPIES, PROJECTION, UNIT, choose, train, units

DATA = COPIES.with_name('maya-choice240.csv')
BUDGETS = (1,4,12)
LAYOUTS = (62,70)
POLICIES = ('fixed','count','order','both','weighted')
RATES = (80,100,125,150,200)
TARGET = RATES.index(125)
KEYS = ('fold','block','gb','policy','band','blob')
COUNTS = ('visits','misses','pulls','admissions','cpu_picks','singles','hits',
          'changed_visits','changed_picks','would_resplit','local_save')
TIMES = tuple(f'cost_{r}' for r in RATES)


@lru_cache(None)
def prices(blob,n,s,h):
    """Cost in 1/180 us. Only singleton IQ1_S work can change rate."""
    require(0<=h<=n-s,'impossible number of copied groups')
    cpu,link,tail = parts('control',blob,n,s)
    work = COSTS[IQ1][0]*UNIT*units(blob)*h
    def cost(rate):
        saving,rem = divmod(work*(rate-100),3*rate)
        require(not rem,'inexact price')
        return max(cpu*3-saving,link*3)+tail*3
    return tuple(map(cost,RATES))


@lru_cache(32768)
def decision(blob,n,bits):
    """Choose one prefix. A set bit marks a singleton with a ready RAM copy."""
    require(0<=bits<1<<n,'bad eligibility mask')
    if not bits:
        return pulls(blob,n)
    return min(range(min(n,16)+1),
               key=lambda s: prices(blob,n,s,(bits>>s).bit_count())[TARGET])


def eligibility(candidates,counts,mask):
    return sum(1<<j for j,e in enumerate(candidates) if counts[e]==1 and e in mask)


class Window:
    def __init__(self,group,scores,mask,blob,policy,rows,baseline):
        self.group,self.scores,self.mask = group,scores,mask
        self.blob,self.policy,self.rows,self.baseline = blob,policy,rows,baseline
        self.scale = COSTS[blob][0]*15
        self.discount = COSTS[IQ1][0]*units(blob)

    def begin(self,t,width,capacity):
        return capacity,()

    def rank(self,t,e,f,last=None):
        value = self.scores[t][e]+512*f
        if self.group[t][0]>6:
            return value
        copied = e in self.mask and (last is not None or self.group[t][1][e]==1)
        if self.policy=='weighted':
            # Reduce positive scores by the CPU work saved at 125% rate.
            return self.scale*value-(self.discount*max(value,0) if copied else 0)
        if self.policy in ('order','both') and last is None and copied:
            # Beneath all uncovered singletons. Multiplicity still comes first.
            return value-(1<<28)
        return value

    def plan(self,t,blob,candidates):
        width,counts,_ = self.group[t]
        self.bits = eligibility(candidates,counts,self.mask)
        n = len(candidates)
        if width<=6 and self.policy in ('count','both','weighted'):
            return decision(blob,n,self.bits)
        return pulls(blob,n)

    def land(self,t,cache,past,candidates,planned,selected,displaced):
        width,counts,_ = self.group[t]
        n,normal = len(candidates),pulls(self.blob,len(candidates))
        cpu = frozenset(candidates[planned:])
        require(selected==candidates[:len(selected)] and n<=width*6,'bad landing')
        if self.policy=='fixed':
            self.baseline[t] = cpu
        diff = self.baseline[t]^cpu
        hits = (self.bits>>planned).bit_count()
        costs = prices(self.blob,n,planned,hits)
        # Reprice a single visit without changing any future landings.
        local = decision(self.blob,n,self.bits) if width<=6 else normal
        saving = (prices(self.blob,n,normal,(self.bits>>normal).bit_count())[TARGET]-
                  prices(self.blob,n,local,(self.bits>>local).bit_count())[TARGET])
        values = (1,n,planned,len(selected),sum(counts[e] for e in cpu),
                  sum(counts[e]==1 for e in cpu),hits,int(bool(diff)),sum(counts[e] for e in diff),
                  int(normal!=local),saving,*costs)
        row = self.rows[band(width)]
        for j,value in enumerate(values):
            row[j] += value


def replay(trace):
    headers,windows,_ = read_trace(trace.read_bytes())
    totals = defaultdict(lambda: [0]*len(COUNTS+TIMES))
    for fold,start,end in FOLDS:
        profile = train(headers,windows,start)['cpu']
        masks = {}
        for block,gb in product(LAYOUTS,BUDGETS):
            chosen,_ = choose(profile,gb*10**9//(block*PROJECTION))
            masks[block,gb] = [set() for _ in headers]
            for layer,e in chosen:
                masks[block,gb][layer].add(e)
        for layer,header in enumerate(headers):
            group = windows[layer][start:end]
            scores = fixed_order(windows[layer][:start],group)
            blob = size(layer)
            for (block,gb),layers in masks.items():
                baseline = {}
                for policy in POLICIES:
                    rows = {b:totals[fold,block,gb,policy,b,blob] for b in BANDS}
                    view = Window(group,scores,layers[layer],blob,policy,rows,baseline)
                    replay_layer(header,group,blob,'lfu',32,True,retention=view.rank,
                                 promote=view.rank,layout=view,ordered_planner=view.plan)
        print(fold,'copy and transfer histories complete',file=sys.stderr,flush=True)
    return [dict(zip(KEYS+COUNTS+TIMES,(*k,*v))) for k,v in sorted(totals.items())]


def controls():
    """Recover the entire fixed arm from the public 229, 231 and 237 counts."""
    cells = defaultdict(lambda: defaultdict(int))
    for r in reference():
        if r['policy']!='control':
            continue
        blob,n,v = r['blob'],r['misses'],r['visits']
        s = pulls(blob,n)
        for block,gb in product(LAYOUTS,BUDGETS):
            c = cells[r['fold'],block,gb,r['band'],blob]
            c['visits'] += v
            c['misses'] += n*v
            c['pulls'] += s*v
            c['admissions'] += r['admissions']
            c['cpu_picks'] += r['cpu_picks']
            for field,value in zip(TIMES,prices(blob,n,s,0)):
                c[field] += v*value
    for block in LAYOUTS:
        path = COPIES if block==70 else COPIES.with_name('maya-pack237-copies.csv')
        with path.open(newline='') as stream:
            for r in csv.DictReader(stream):
                blob,n,h = (int(r[k]) for k in ('blob','misses','hits'))
                s = pulls(blob,n)
                base = prices(blob,n,s,0)
                hit = prices(blob,n,s,h)
                for gb in BUDGETS:
                    c = cells[r['fold'],block,gb,r['band'],blob]
                    v = int(r[f'cpu_{gb}'])
                    c['hits'] += v*h
                    c['singles'] += int(r['all'])*h
                    for field,a,b in zip(TIMES,base,hit):
                        c[field] += v*(b-a)
    return cells


def audit(rows):
    keys = [tuple(r[k] for k in KEYS) for r in rows]
    expected = product((f for f,_,_ in FOLDS),LAYOUTS,BUDGETS,POLICIES,BANDS,(IQ1,IQ2))
    require(keys==sorted(expected),'incomplete, duplicated or unsorted comparison')
    refs = controls()
    for r in rows:
        f,block,gb,policy,b,blob = (r[k] for k in KEYS)
        c = refs[f,block,gb,b,blob]
        v,n,s,a,p,one,h,d,q,changed,save = (r[k] for k in COUNTS)
        hi = {'1':1,'2-6':6,'7-16':16}[b]
        cpu = n-s
        require(v==c['visits']>0 and 0<=a<=s<=min(n,16*v) and n<=hi*6*v,'invalid split')
        require(0<=h<=one<=cpu and one+2*(cpu-one)<=p<=min(one+hi*(cpu-one),hi*6*v-s),
                'invalid CPU group or copy count')
        require(0<=d<=v and d<=q<=min(d*hi*6,p+c['cpu_picks']) and
                abs(p-c['cpu_picks'])<=q and (q+p+c['cpu_picks'])%2==0,'invalid backend changes')
        require(0<=changed<=v and 0<=save and (changed or save==0),'invalid local saving')
        require(b!='7-16' or changed==0,'unexpected change to wide window planner')
        values = [r[field] for field in TIMES]
        require(values==sorted(values,reverse=True) and values[-1]>0,'invalid costs')
        if policy=='fixed':
            require(not d and all(r[k]==c[k] for k in COUNTS[:7]+TIMES),'fixed replay drift')


def summaries(rows):
    audit(rows)
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in KEYS[:4])
        groups[key+(r['band'],)].append(r)
        if r['band']!='7-16':
            groups[key+('1-6',)].append(r)
    for (f,block,gb,p,b),group in sorted(groups.items()):
        fixed = groups[f,block,gb,'fixed',b]
        totals = {k:sum(r[k] for r in group) for k in COUNTS+TIMES}
        ref = {k:sum(r[k] for r in fixed) for k in ('local_save',*TIMES)}
        saved = {f'vs_fixed_pct_{rate}':f'{100*(ref[k]-totals[k])/ref[k]:.4f}'
                 for rate,k in zip(RATES,TIMES)}
        yield dict(fold=f,block=block,gb=gb,policy=p,widths=b,
                   **{k:totals[k] for k in COUNTS[:-1]},
                   pull_bytes=sum(r['blob']*r['pulls'] for r in group),
                   extra_weight_bytes=sum(units(r['blob'])*r['hits'] for r in group)*PROJECTION*(block-50),
                   base_us=ref['cost_100']//UNIT,model_us_125=f"{totals['cost_125']/UNIT:.3f}",
                   vs_original_pct_125=f"{100*(1-totals['cost_125']/ref['cost_100']):.4f}",
                   count_only_local_pct=f"{100*ref['local_save']/ref['cost_125']:.4f}",**saved)


def load(path=DATA):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ())==KEYS+COUNTS+TIMES,'unexpected columns')
        return [{k:v if k in ('fold','policy','band') else int(v) for k,v in r.items()} for r in reader]


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='verify public counts with the private route capture')
    opt = parser.parse_args()
    rows = load()
    if opt.trace:
        require(rows==replay(opt.trace),'changed replay')
    write(list(summaries(rows)))


if __name__=='__main__':
    main()
