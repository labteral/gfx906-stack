#!/usr/bin/env python3
"""Compare duplicate and replacement IQ1_S records at an unchanged transfer split.

Keep the capture private. Only aggregated counts are required to reprice
the CPU and PCIe work. A replacement needs a future inverse conversion.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_ring217 import band, BANDS
from maya_copies231 import (DATA as COPIES, PROJECTION, UNIT as BASE_UNIT, MAX_SLOTS,
                            choose, load, timing, units)

DATA = COPIES.with_name('maya-replace249.csv')
SLOTS = COPIES.with_name('maya-replace249-slots.csv')
BUDGETS = (1,4,12)
ARMS = tuple(product(BUDGETS,('duplicate','frequency','priced')))
COLUMNS = {arm:f'{arm[1]}_{arm[0]}' for arm in ARMS}
KEYS = ('fold','band','blob','misses','hits','expanded')
SETTINGS = ('fold','gb','policy','full','mixed')
BLOCK = 64
EXTRA = BLOCK-50  # 250 reserves the one-line layout.
LAYOUTS = {64:('line246','replace249'),58:('trit281','replace283')}
UNIT = 74700  # integer units per us, divisible by 180, 150 and 166


def delta(blob,block=BLOCK):
    require(block in LAYOUTS,'unsupported record size')
    return units(blob)*(block-50)*PROJECTION


def price(blob,block=BLOCK):
    extra,rem = divmod(COSTS[blob][2]*delta(blob,block)*UNIT,blob)
    require(not rem,'inexact link coefficient')
    return extra


def score(blob,singles,transfers,block=BLOCK):
    # 1.25x makes a projection's cost fall by a fifth. One IQ1_S
    # projection costs one third of the original full expert.
    return max(0,COSTS[IQ1][0]*(UNIT//15)*units(blob)*singles-price(blob,block)*transfers)


class Census:
    def __init__(self,layer,group,profile=None,view=None,hist=None):
        self.layer,self.group,self.blob = layer,group,size(layer)
        self.profile,self.view,self.hist = profile,view,hist

    def begin(self,t,width,capacity):
        return capacity,()

    def land(self,t,cache,past,candidates,planned,selected,displaced):
        width,counts,_ = self.group[t]
        require(planned==pulls(self.blob,len(candidates)) and selected==candidates[:len(selected)],
                'changed transfer plan')
        cpu = [e for e in candidates[planned:] if counts[e]==1]
        gpu = candidates[:planned]  # Staging without admission still moves the blob.
        if self.profile is not None:
            self.profile[0].update(cpu)
            self.profile[1].update(gpu)
            return
        for arm,mask in self.view.items():
            hits = sum(e in mask for e in cpu)
            expanded = 0 if arm[1]=='duplicate' else sum(e in mask for e in gpu)
            if hits or expanded:
                self.hist[band(width),self.blob,len(candidates),hits,expanded][arm] += 1


def observe(header,layer,windows,a,b,**options):
    group = windows[a:b]
    table = fixed_order(windows[:a],group)
    def rank(t,e,f,last=None):
        return table[t][e]+512*f
    replay_layer(header,group,size(layer),'lfu',32,True,retention=rank,promote=rank,
                 layout=Census(layer,group,**options))


def train(headers,windows,start,block=BLOCK):
    freq,priced = {},{}
    for layer,header in enumerate(headers):
        singles,transfers = Counter(),Counter()
        observe(header,layer,windows[layer],start//2,start,profile=(singles,transfers))
        blob = size(layer)
        for e,n in singles.items():
            require(e!=header[0],'static expert was missing')
            freq[layer,e] = units(blob)*n
            priced[layer,e] = score(blob,n,transfers[e],block)
    return freq,priced


def plan(profile,arm,block=BLOCK):
    freq,priced = profile
    gb,policy = arm
    require(arm in ARMS and block in LAYOUTS,'bad replacement policy or record size')
    capacity = gb*10**9//((block if policy=='duplicate' else block-50)*PROJECTION)
    return choose(priced if policy=='priced' else freq,capacity)


def replay(trace,block=BLOCK):
    headers,windows,_ = read_trace(trace.read_bytes())
    rows,placements = [],[]
    for fold,start,end in FOLDS:
        profile = train(headers,windows,start,block)
        layers = [defaultdict(set) for _ in headers]
        for arm in ARMS:
            selected,counts = plan(profile,arm,block)
            placements.append(dict(zip(SETTINGS,(fold,*arm,*counts))))
            for layer in layers:
                layer[arm] = set()
            for layer,e in selected:
                layers[layer][arm].add(e)
        hist = defaultdict(Counter)
        for layer,header in enumerate(headers):
            observe(header,layer,windows[layer],start,end,view=layers[layer],hist=hist)
        for key,counts in sorted(hist.items()):
            rows.append(dict(zip(KEYS,(fold,*key)),**{c:counts[a] for a,c in COLUMNS.items()}))
        print(fold,'replacement replay complete',file=sys.stderr,flush=True)
    return rows,placements


def payload(counts,policy,block=BLOCK):
    require(block in LAYOUTS,'unsupported record size')
    return PROJECTION*(3*counts[0]+2*counts[1])*(block if policy=='duplicate' else block-50)


def audit(rows,placements,block=BLOCK):
    import maya_copies231 as previous
    reader = LAYOUTS[block][0]
    old = load(DATA.with_name(f'maya-{reader}-copies.csv'),previous.INDEX+tuple(previous.COLUMNS.values()))
    limits = load(SLOTS.with_name(f'maya-{reader}-slots.csv'),SETTINGS)
    base,original = previous.audit(old,limits,block)
    slots = {}
    require([tuple(r[k] for k in SETTINGS[:3]) for r in placements]==[(f,*a) for f,_,_ in FOLDS for a in ARMS],
            'missing or repeated budget')
    for r in placements:
        f,gb,p = r['fold'],r['gb'],r['policy']
        counts = r['full'],r['mixed']
        require(all(0<=n<=cap for n,cap in zip(counts,MAX_SLOTS)) and 0<payload(counts,p,block)<=gb*10**9,
                'invalid selection size')
        slots[f,gb,p] = counts
        if p=='duplicate':
            require(original[f,gb,'cpu']==counts,'changed duplicate selection')
    keys = [tuple(r[k] for k in KEYS) for r in rows]
    require(keys==sorted(set(keys)),'unsorted or repeated bucket')
    expected = Counter()
    tails = defaultdict(Counter)
    for r in old:
        key = tuple(r[k] for k in previous.INDEX)
        tails[key[:-1]][key[-1]] = r['all']
        for gb in BUDGETS:
            if r[f'cpu_{gb}']:
                expected[key,gb] = r[f'cpu_{gb}']
    seen,duplicates = defaultdict(Counter),Counter()
    for key,r in zip(keys,rows):
        f,b,blob,n,h,x = key
        visit = key[:4]
        require(visit in base and 0<=h<=n-pulls(blob,n) and 0<=x<=pulls(blob,n) and h+x and
                any(r[c] for c in COLUMNS.values()),'impossible CPU or transfer count')
        for (gb,p),col in COLUMNS.items():
            v = r[col]
            if not v:
                continue
            require(v>0 and h+x<=slots[f,gb,p][int(blob==IQ2)],'impossible placement count')
            seen[visit,gb,p][h] += v
            if p=='duplicate':
                require(x==0,'duplicate on the wire')
                duplicates[key[:-1],gb] += v
    require(duplicates==expected,f'duplicate histogram differs from {reader}')
    for (visit,gb,p),hist in seen.items():
        require(sum(hist.values())<=base[visit],'too many visits')
        available = used = 0
        for h in range(max(max(hist),max(tails[visit],default=0)),0,-1):
            used += hist[h]
            available += tails[visit][h]
            require(used<=available,'too many singletons')
    return base,slots


@lru_cache(None)
def terms(blob,n,h,x,rate,block=BLOCK):
    require(rate in (100,125,150,200) and 0<=x<=pulls(blob,n) and 0<=h<=n-pulls(blob,n),
            'invalid reprice')
    saved,rem = divmod(COSTS[IQ1][0]*UNIT*units(blob)*h*(rate-100),3*rate)
    require(not rem,'inexact CPU discount')
    # max(C,L) - max(C-saved,L+penalty) = min(saved, max(C-L,0)-penalty).
    return saved,timing(blob,n)[2]*(UNIT//BASE_UNIT)-x*price(blob,block)


def saving(hist,rate,us=0,block=BLOCK):
    require(type(us) is int and us>=0,'invalid conversion cost')
    total = 0
    for key,v in hist.items():
        saved,room = terms(*key,rate,block)
        total += v*min(saved,room-key[-1]*us*UNIT)
    return total


def crossover(hist,reference,block=BLOCK):
    """First whole extra us per expanded pull at which the advantage vanishes."""
    if saving(hist,125,0,block)<=reference:
        return 0
    if not any(k[-1] for k in hist):
        return None
    low,high = 0,1
    while saving(hist,125,high,block)>reference:
        low,high = high,high*2
    while high-low>1:
        mid = (low+high)//2
        if saving(hist,125,mid,block)>reference:
            low = mid
        else:
            high = mid
    return high


def all_singles(block=BLOCK):
    """Same fixed split. Charge the original 50-byte reader on every eligible group."""
    import maya_copies231 as previous
    reader = LAYOUTS[block][0]
    data = load(DATA.with_name(f'maya-{reader}-copies.csv'),previous.INDEX+tuple(previous.COLUMNS.values()))
    hist = defaultdict(Counter)
    for r in data:
        if not r['all']:
            continue
        blob,n,h = r['blob'],r['misses'],r['hits']
        work = COSTS[IQ1][0]*(UNIT//3)*units(blob)*h
        room = timing(blob,n)[2]*(UNIT//BASE_UNIT)
        if room:
            hist[r['fold'],r['band']][work,room] += r['all']
    return hist


def equal_rate(hist,goal):
    """Smallest rate gain in basis points matching the policy, capped at 2x."""
    def enough(bp):
        scale = 10000+bp
        return sum(v*min(work*bp,room*scale) for (work,room),v in hist.items())>=goal*scale
    if goal<=0:
        return 0
    if not enough(10000):
        return None
    low,high = 0,10000
    while high-low>1:
        mid = (low+high)//2
        if enough(mid):
            high = mid
        else:
            low = mid
    return high


def summaries(rows,placements,block=BLOCK,overall=False):
    base,slots = audit(rows,placements,block)
    original = all_singles(block)
    grouped = defaultdict(Counter)
    for r in rows:
        key = tuple(r[k] for k in KEYS[2:])
        for arm,col in COLUMNS.items():
            if r[col]:
                grouped[r['fold'],r['band'],arm][key] += r[col]
    for fold,_,_ in FOLDS:
        for widths in (('1-16',) if overall else (*BANDS,'1-6')):
            bands = {'1-16':BANDS, '1-6':BANDS[:2]}.get(widths,(widths,))
            eligible = Counter()
            for b in bands:
                eligible.update(original[fold,b])
            visits = baseline = pulls_total = 0
            for (f,b,blob,n),v in base.items():
                if f==fold and b in bands:
                    visits += v
                    pulls_total += v*pulls(blob,n)
                    baseline += v*timing(blob,n)[1]*(UNIT//BASE_UNIT)
            for gb,policy in ARMS:
                hist = Counter()
                for b in bands:
                    hist.update(grouped[fold,b,(gb,policy)])
                hits = expanded = wire = extra = 0
                for (blob,n,h,x),v in hist.items():
                    hits += v*h
                    expanded += v*x
                    wire += v*x*delta(blob,block)
                    extra += v*h*delta(blob,block)
                if policy=='duplicate':
                    duplicate = saving(hist,125,0,block)
                amount = {f'saving_pct_{r}':f'{100*saving(hist,r,0,block)/baseline:.4f}' for r in (100,125,150,200)}
                yield dict(fold=fold,widths=widths,gb=gb,policy=policy,
                           payload_bytes=payload(slots[fold,gb,policy],policy,block),visits=visits,
                           hits=hits,extra_singleton_bytes=extra,pulls=pulls_total,expanded=expanded,
                           extra_link_bytes=wire,base_us=baseline//UNIT,**amount,
                           saving_pct_125_plus25=f'{100*saving(hist,125,25,block)/baseline:.4f}',
                           first_loss_us=crossover(hist,duplicate,block) if policy!='duplicate' else None,
                           match_all_singletons_bp=equal_rate(eligible,saving(hist,125,0,block)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='verify public counts with the original private route capture')
    parser.add_argument('--trit281',action='store_true',help='use 58-byte records for experiment 283')
    parser.add_argument('--overall',action='store_true',help='combine all widths before finding crossovers')
    opt = parser.parse_args()
    block = 58 if opt.trit281 else BLOCK
    tag = LAYOUTS[block][1]
    rows = load(DATA.with_name(f'maya-{tag}.csv'),KEYS+tuple(COLUMNS.values()))
    placements = load(SLOTS.with_name(f'maya-{tag}-slots.csv'),SETTINGS)
    if opt.trace:
        require((rows,placements)==replay(opt.trace,block),'changed replacement replay')
    write(list(summaries(rows,placements,block,opt.overall)))


if __name__=='__main__':
    main()
