#!/usr/bin/env python3
"""Replay expanded host records that are ineligible for GPU placement.

Keep the original ranks and widths. Recompute the split, admissions, evictions
and CPU/GPU assignments for each private selection. Export only group totals.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode=True
from maya_cache_replay import COSTS, IQ1, IQ2, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_ring217 import band, BANDS
from maya_balance229 import parts, load as reference
from maya_choice240 import TARGET, prices
from maya_copies231 import MAX_SLOTS, UNIT, PROJECTION, choose, load, units
import maya_replace249 as replace

DATA = replace.DATA.with_name('maya-cpu250.csv')
ARMS = ((0,'control'),*product(replace.BUDGETS,('frequency','priced','repeat')))
KEYS = ('fold','gb','policy','band','blob')
COUNTS = ('visits','misses','pulls','admissions','cpu_picks','singles','repeated','extra_positions',
          'changed_visits','to_cpu','to_gpu')
TIMES = ('cost_100','cost_125','cost_150','cost_200','half_125','full_125','serial_125')
FIELDS = KEYS+('experts',)+COUNTS+TIMES


def masks(headers,windows,start):
    freq,priced = replace.train(headers,windows,start)
    # A CPU-only expert must handle all its repetitions, even if the
    # original placement would have kept it in VRAM for the entire visit.
    repeats = Counter()
    for layer,group in enumerate(windows):
        for _,counts,_ in group[start//2:start]:
            for e,hits in counts.items():
                if hits>1:
                    repeats[layer,e] += hits-1
    guarded = {key:max(0,s-repeats[key]*units(size(key[0]))*COSTS[IQ1][0]*(replace.UNIT//3))
               for key,s in priced.items()}
    for gb,policy in ARMS:
        if not gb:
            yield (gb,policy),frozenset(),(0,0)
        elif policy=='repeat':
            yield (gb,policy),*choose(guarded,gb*10**9//(replace.EXTRA*PROJECTION))
        else:
            yield (gb,policy),*replace.plan((freq,priced),(gb,policy))


@lru_cache(None)
def cut(blob,n,reserved,singles):
    require(0<=singles<=reserved<=n<=96,'invalid CPU-only count')
    if not reserved:
        return pulls(blob,n)
    return min(range(min(n-reserved,16)+1),key=lambda s:prices(blob,n,s,singles)[TARGET])


@lru_cache(65536)
def costs(blob,n,s,singles,multi,more):
    """Fixed decisions. Reprice the extra positions of selected repeated groups."""
    require(0<=multi<=more and (multi>0)==(more>0) and singles+multi<=n-s,
            'impossible repeated groups')
    base = prices(blob,n,s,singles)
    cpu,link,tail = (v*3 for v in parts('control',blob,n,s))
    projection = COSTS[IQ1][0]*(UNIT//3)*units(blob)
    discount = singles*(projection//5)
    def reprice(extra):
        return max(cpu-discount+extra,link)+tail
    require(base[TARGET]==reprice(0),'inconsistent rate')
    return (*base[1:],reprice(more*projection//2),reprice(more*projection),
            reprice((4*more-multi)*(projection//5)))


class Window:
    def __init__(self,group,scores,mask,blob,rows,baseline,control):
        self.group,self.scores,self.mask,self.blob = group,scores,mask,blob
        self.rows,self.baseline,self.control = rows,baseline,control

    def begin(self,t,width,capacity):
        return capacity,()

    def rank(self,t,e,f,last=None):
        return self.scores[t][e]+512*f

    def plan(self,t,blob,candidates):
        counts = self.group[t][1]
        self.reserved = sum(e in self.mask for e in candidates)
        self.singles = sum(e in self.mask and counts[e]==1 for e in candidates)
        return cut(blob,len(candidates),self.reserved,self.singles)

    def land(self,t,cache,past,candidates,planned,selected,displaced):
        width,counts,_ = self.group[t]
        cpu = frozenset(candidates[planned:])
        require(not self.mask.intersection(cache) and self.mask.intersection(counts)==cpu&self.mask and
                self.reserved==len(cpu&self.mask),'illegal transfer or missing CPU-only group')
        if self.control:
            self.baseline[t] = cpu
        before = self.baseline[t]
        more = sum(counts[e]-1 for e in cpu&self.mask)
        multi = self.reserved-self.singles
        terms = costs(self.blob,len(candidates),planned,self.singles,multi,more)
        values = (1,len(candidates),planned,len(selected),sum(counts[e] for e in cpu),
                  self.singles,multi,more,int(cpu!=before),sum(counts[e] for e in cpu-before),
                  sum(counts[e] for e in before-cpu),*terms)
        row = self.rows[band(width)]
        for j,v in enumerate(values):
            row[j] += v


def replay(trace):
    headers,windows,_ = read_trace(trace.read_bytes())
    totals = defaultdict(lambda:[0]*len(COUNTS+TIMES))
    counts = {}
    for fold,start,end in FOLDS:
        plans = {}
        for arm,chosen,slots in masks(headers,windows,start):
            plan = [set() for _ in headers]
            for l,e in chosen:
                plan[l].add(e)
            plans[arm] = list(map(frozenset,plan))
            counts[(fold,*arm)] = slots
        for layer,header in enumerate(headers):
            group = windows[layer][start:end]
            scores = fixed_order(windows[layer][:start],group)
            blob,baseline = size(layer),{}
            for (gb,policy),plan in plans.items():
                rows = {b:totals[fold,gb,policy,b,blob] for b in BANDS}
                w = Window(group,scores,plan[layer],blob,rows,baseline,gb==0)
                replay_layer(header,group,blob,'lfu',32,True,retention=w.rank,promote=w.rank,layout=w,
                             ordered_planner=w.plan,cpu_only=w.mask)
        print(fold,'CPU-only histories complete',file=sys.stderr,flush=True)
    return [dict(zip(FIELDS,(*k,counts[k[:3]][int(k[-1]==IQ2)],*v))) for k,v in sorted(totals.items())]


def controls():
    totals = defaultdict(Counter)
    for r in reference():
        if r['policy']!='control':
            continue
        blob,n,v = r['blob'],r['misses'],r['visits']
        s = pulls(blob,n)
        t = totals[r['fold'],r['band'],blob]
        t.update(visits=v,misses=v*n,pulls=v*s,admissions=r['admissions'],cpu_picks=r['cpu_picks'])
        t['picks'] += r['rows']*6
        cpu,wire,tail = parts('control',blob,n,s)
        t['time'] += (max(cpu,wire)+tail)*3*v
    return totals


def audit(rows):
    expected = [(f,*arm,b,blob) for f,_,_ in FOLDS for arm in ARMS for b in BANDS for blob in (IQ1,IQ2)]
    require([tuple(r[k] for k in KEYS) for r in rows]==sorted(expected),'incomplete CPU-only table')
    refs = controls()
    sizes = {}
    fixed = {(r['fold'],r['gb'],r['policy']):(r['full'],r['mixed'])
             for r in load(replace.SLOTS,replace.SETTINGS)}
    for r in rows:
        fold,gb,policy,b,blob = (r[k] for k in KEYS)
        cap = {'1':1,'2-6':6,'7-16':16}[b]
        ref = refs[fold,b,blob]
        key = fold,gb,policy
        e = r['experts']
        require(sizes.setdefault((*key,blob),e)==e and 0<=e<=MAX_SLOTS[int(blob==IQ2)],'changed selection')
        v,n,s,a,p,h,m,q,d,x,y = (r[k] for k in COUNTS)
        require(v==ref['visits'] and 0<=a<=s<=min(n,16*v) and n<=ref['picks'],'invalid placement')
        require(0<=m<=q<=m*(cap-1) and 0<=h and h+m<=min(n-s,v*e) and n-s+q<=p<=ref['picks'],
                'invalid position counts')
        require(p==ref['cpu_picks']+x-y and 0<=y<=ref['cpu_picks'] and 0<=x<=ref['picks']-ref['cpu_picks']
                and 0<=d<=min(v,x+y) and x+y<=6*cap*d,'invalid backend changes')
        base,fast,faster,twice,half,full,serial = (r[k] for k in TIMES)
        require(0<twice<=faster<=fast<=base and fast<=half<=serial<=full,'invalid cost ordering')
        require(full-fast<=q*COSTS[IQ1][0]*(UNIT//3)*units(blob),'excessive repetition charge')
        require(m or fast==full,'missing repetition')
        if not gb:
            require(not (e or h or m or q or d or x or y) and all(r[k]==ref[k] for k in COUNTS[:5])
                    and all(r[k]==ref['time'] for k in TIMES),'changed control')
    for f,_,_ in FOLDS:
        for gb,policy in ARMS[1:]:
            key = f,gb,policy
            counts = tuple(sizes[(*key,b)] for b in (IQ1,IQ2))
            require(0<replace.payload(counts,policy)<=gb*10**9,'RAM cap exceeded')
            if policy!='repeat':
                require(counts==fixed[key],'changed replacement profile')
    return refs,sizes


def summaries(rows):
    refs,sizes = audit(rows)
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in KEYS[:3])
        groups[(*key,r['band'])].append(r)
        if r['band']!='7-16':
            groups[(*key,'1-6')].append(r)
    for (fold,gb,policy,widths),group in sorted(groups.items()):
        actual = {k:sum(r[k] for r in group) for k in COUNTS+TIMES}
        base = sum(refs[fold,r['band'],r['blob']]['time'] for r in group)
        counts = tuple(sizes[fold,gb,policy,b] for b in (IQ1,IQ2))
        changes = {k+'_pct':f'{100*(1-actual[k]/base):.4f}' for k in TIMES}
        pull_bytes = sum(r['blob']*r['pulls'] for r in group)
        control_bytes = sum(r['blob']*refs[fold,r['band'],r['blob']]['pulls'] for r in group)
        # One read per selected singleton and one per position under serial fallback.
        extra = sum(replace.delta(r['blob'])*(r['singles']+r['repeated']+r['extra_positions']) for r in group)
        yield dict(fold=fold,widths=widths,gb=gb,policy=policy,experts=sum(counts),
                   payload_bytes=replace.payload(counts,policy),**{k:actual[k] for k in COUNTS},
                   changed_picks=actual['to_cpu']+actual['to_gpu'],pull_byte_delta=pull_bytes-control_bytes,
                   serial_expansion_bytes=extra,control_us=base//UNIT,**changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='verify counts against the original private route capture')
    opt = parser.parse_args()
    rows = load(DATA,FIELDS)
    if opt.trace:
        require(rows==replay(opt.trace),'changed CPU-only replay')
    write(list(summaries(rows)))


if __name__=='__main__':
    main()
