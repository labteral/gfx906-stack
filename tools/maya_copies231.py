#!/usr/bin/env python3
"""Compare equal RAM budgets for static CPU copies under an unchanged rank131 split."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import accumulate, product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, LAYERS, MIXED, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_ring217 import band, BANDS
from maya_balance229 import DATA as BASE, load as reference, parts, UNIT as BASE_UNIT

DATA = BASE.with_name('maya-copies231.csv')
BUDGETS = (1, 4, 12, 24)
POLICIES = ('routes', 'cpu', 'exposed')
ARMS = tuple(product(BUDGETS, POLICIES)) + ((0,'all'),)
PROJECTION = 2304*5120//256
PACKED = 70*PROJECTION
UNIT = 3*BASE_UNIT  # one third of the original CPU work at 1.25x, 1.5x and 2x
MAX_SLOTS = (383*(LAYERS-len(MIXED)), 383*len(MIXED))
KEYS = ('fold','gb','policy','band','blob','misses','hits')
FIELDS = KEYS+('visits','full','mixed')


def units(blob):
    require(blob in (IQ1,IQ2),'unexpected format')
    return 3 if blob == IQ1 else 2


@lru_cache(None)
def timing(blob, n):
    s = pulls(blob,n)
    c, link, tail = parts('control',blob,n,s)
    return n-s, 3*(max(c,link)+tail), 3*max(c-link,0)


def choose(scores, capacity):
    """Take a prefix per size class, maximize the combined score within a unit budget."""
    require(capacity >= 0,'negative budget')
    pools = {IQ1:[], IQ2:[]}
    for key, value in scores.items():
        require(0 <= key[0] < LAYERS and 0 <= key[1] < 384 and value >= 0,'invalid placement score')
        if value:
            pools[size(key[0])].append((-value,key))
    a,b = (sorted(pools[k]) for k in (IQ1, IQ2))
    x,y = (list(accumulate((-v for v,_ in group),initial=0)) for group in (a,b))
    # Prefer fewer payload bytes on a tie, then the smaller mixed prefix.
    def pair(j):
        i = min(len(a), (capacity-2*j)//3)
        return x[i]+y[j], -(3*i+2*j), -j, i
    _,_,neg_j,i = max(pair(j) for j in range(min(len(b),capacity//2)+1))
    j = -neg_j
    return frozenset(key for _,key in a[:i]+b[:j]), (i,j)


class Census:
    def __init__(self, layer, group, profile=None, view=None, hist=None):
        self.layer, self.group, self.blob = layer,group,size(layer)
        self.profile, self.view, self.hist = profile,view,hist

    def begin(self, t, width, capacity):
        return capacity, ()

    def land(self, t, cache, past, candidates, planned, selected, displaced):
        width,counts,_ = self.group[t]
        n = len(candidates)
        entries,_,gap = timing(self.blob,n)
        require(n-planned == entries and selected == candidates[:len(selected)],'incorrect split')
        singles = [(self.layer,e) for e in candidates[planned:] if counts[e]==1]
        if self.profile is not None:
            k = units(self.blob)
            for e,hits in counts.items():
                self.profile['routes'][self.layer,e] += k*hits
            for key in singles:
                self.profile['cpu'][key] += k
                # Cap the benefit of one 2x copy at that visit's visible CPU delay.
                self.profile['exposed'][key] += min(COSTS[IQ1][0]*UNIT*k//6, gap)
            return
        for arm,(chosen,_) in self.view.items():
            hits = len(singles) if chosen is None else sum(key in chosen for key in singles)
            if hits:
                self.hist[arm,band(width),self.blob,n,hits] += 1


def observe(header, layer, windows, start, end, **kwargs):
    group = windows[start:end]
    table = fixed_order(windows[:start],group)
    def rank(t,e,f,last=None):
        return table[t][e] + 512*f
    replay_layer(header,group,size(layer),'lfu',32,True,retention=rank,promote=rank,
                 layout=Census(layer,group,**kwargs))


def train(headers,windows,start):
    profile = {p:Counter() for p in POLICIES}
    for layer,header in enumerate(headers):
        observe(header,layer,windows[layer],start//2,start,profile=profile)
        for scores in profile.values():
            scores.pop((layer,header[0]),None)
    return profile


def replay(trace,block_bytes=70):
    require(block_bytes in (58,62,64,70),'unknown copy format')
    headers,windows,_ = read_trace(trace.read_bytes())
    rows = []
    for fold,start,end in FOLDS:
        # Learn from a disjoint past interval. Freeze every decision before seeing test routes.
        profile = train(headers,windows,start)
        view = {(gb,p):choose(profile[p],gb*10**9//(block_bytes*PROJECTION)) for gb,p in ARMS if gb}
        view[0,'all'] = None,MAX_SLOTS
        hist = Counter()
        for layer,header in enumerate(headers):
            observe(header,layer,windows[layer],start,end,view=view,hist=hist)
        for (arm,b,blob,n,h),v in sorted(hist.items()):
            rows.append(dict(zip(FIELDS,(fold,*arm,b,blob,n,h,v,*view[arm][1]))))
        print(fold,'profile and test replayed',file=sys.stderr,flush=True)
    return sorted(rows,key=lambda r: tuple(r[k] for k in KEYS))


SLOTS = DATA.with_name('maya-copies231-slots.csv')
INDEX = ('fold','band','blob','misses','hits')
COLUMNS = {(g,p): (f'{p}_{g}' if g else p) for g,p in ARMS}


def compress(rows):
    hist, placements = {}, {}
    for r in rows:
        key = tuple(r[k] for k in INDEX)
        arm = r['gb'],r['policy']
        slot = r['fold'],*arm
        counts = r['full'],r['mixed']
        require(placements.setdefault(slot,counts)==counts,'placement changed after scoring')
        row = hist.setdefault(key,dict(zip(INDEX,key)))
        col = COLUMNS[arm]
        require(col not in row,'duplicate bucket')
        row[col] = r['visits']
    sizes = [dict(zip(('fold','gb','policy','full','mixed'),(*key,*counts)))
             for key,counts in sorted(placements.items())]
    return [dict(zip(INDEX,key),**{c:row.get(c,0) for c in COLUMNS.values()})
            for key,row in sorted(hist.items())], sizes


def load(path, columns):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ())==columns,'unexpected columns')
        return [{k:v if k in ('fold','policy','band') else int(v) for k,v in row.items()} for row in reader]


def payload(full, mixed, block_bytes=70):
    require(block_bytes in (58,62,64,70),'unknown copy format')
    return block_bytes*PROJECTION*(3*full+2*mixed)


def audit(hist, sizes, block_bytes=70):
    from maya_reuse import read_public
    slots = {}
    for r in sizes:
        fold,gb,p = r['fold'],r['gb'],r['policy']
        counts = r['full'],r['mixed']
        require((gb,p) in ARMS and (fold,gb,p) not in slots and
                all(0<=n<=limit for n,limit in zip(counts,MAX_SLOTS)), 'invalid slots')
        actual = payload(*counts,block_bytes)
        require(0<actual<=gb*10**9 if gb else counts==MAX_SLOTS, 'RAM budget exceeded')
        slots[fold,gb,p] = counts
    require(set(slots)=={(f,*a) for f,_,_ in FOLDS for a in ARMS},'missing placement')
    base = {(v['fold'],v['band'],v['blob'],v['misses']):v['visits']
            for v in reference() if v['policy']=='control'}
    expected,held = Counter(),Counter()
    for r in read_public():
        if (r['scope'],r['policy'],r['lane'])==('held','rank131','cpu'):
            expected[band(r['width']),r['blob_bytes']] += r['n1']
    keys = [tuple(r[k] for k in INDEX) for r in hist]
    require(keys==sorted(set(keys)), 'unsorted or repeated bucket')
    # Every selected group is a subset of the singleton CPU groups on that visit.
    # Going from large hit counts to small ones checks every cumulative tail.
    tails = defaultdict(Counter)
    for r,key in zip(reversed(hist),reversed(keys)):
        f,b,blob,n,h = key
        visit = key[:-1]
        require(visit in base and 1<=h<=timing(blob,n)[0] and any(r[c] for c in COLUMNS.values()),
                'impossible group count')
        t = tails[visit]
        for (gb,p),col in COLUMNS.items():
            value = r[col]
            count = slots[f,gb,p][int(blob==IQ2)]
            require(value>=0 and (not value or h<=count),'invalid visit count')
            t[col] += value
        require(max(t.values())==t['all']<=base[visit],'hits exceed available visits')
        if f=='held':
            held[b,blob] += r['all']*h
    require(expected==held,'changed singleton count')
    return base,slots


def benefit(blob,n,h,rate):
    """Time units saved by a hypothetical rate change limited by simultaneous transfers."""
    count,_,gap = timing(blob,n)
    require(0<=h<=count and rate in (125,150,200),'invalid cost scenario')
    num = COSTS[IQ1][0]*UNIT*units(blob)*h*(rate-100)
    saving,rem = divmod(num,3*rate)
    require(not rem,'inexact price')
    return min(gap,saving)


def summaries(hist, sizes, block_bytes=70):
    base,slots = audit(hist,sizes,block_bytes)
    for f,_,_ in FOLDS:
        for widths in (*BANDS,'1-6'):
            bands = ('1','2-6') if widths=='1-6' else (widths,)
            visits,groups,elapsed = 0,0,0
            for (fold,b,blob,n),v in base.items():
                if fold==f and b in bands:
                    cpu,wall,_ = timing(blob,n)
                    visits += v
                    groups += cpu*v
                    elapsed += wall*v
            require(elapsed>0 and elapsed%UNIT==0,'empty or inexact baseline')
            rows = [r for r in hist if r['fold']==f and r['band'] in bands]
            for (gb,p),column in COLUMNS.items():
                hits = projections = exposed = 0
                saved = Counter()
                for r in rows:
                    if not r[column]:
                        continue
                    v,blob,n,h = r[column],r['blob'],r['misses'],r['hits']
                    hits += v*h
                    projections += units(blob)*v*h
                    exposed += v*h*(timing(blob,n)[2]>0)
                    for rate in (125,150,200):
                        saved[rate] += benefit(blob,n,h,rate)*v
                full,mixed = slots[f,gb,p]
                yield dict(fold=f,widths=widths,gb=gb,policy=p,payload_bytes=payload(full,mixed,block_bytes),
                           visits=visits,cpu_groups=groups,hits=hits,cpu_later_hits=exposed,projections=projections,
                           extra_weight_bytes=projections*PROJECTION*(block_bytes-50),base_us=elapsed//UNIT,
                           **{f'saving_pct_{rate}':f'{100*saved[rate]/elapsed:.4f}' for rate in (125,150,200)})


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    layout=parser.add_mutually_exclusive_group()
    layout.add_argument('--pack237',action='store_true',help='use 62-byte copies for the same RAM limits')
    layout.add_argument('--line246',action='store_true',help='use single cache line copies for the same RAM limits')
    layout.add_argument('--trit281',action='store_true',help='use 58-byte copies for the same RAM limits')
    parser.add_argument('--trace',type=Path,help='check aggregate histograms against the original private capture')
    opt = parser.parse_args()
    formats = {'trit281':58, 'pack237':62, 'line246':64}
    tag = next((name for name in formats if getattr(opt,name)), '')
    block_bytes = formats.get(tag,70)
    hist = load(DATA.with_name('maya-'+tag+'-copies.csv') if tag else DATA,INDEX+tuple(COLUMNS.values()))
    slots = load(DATA.with_name('maya-'+tag+'-slots.csv') if tag else SLOTS,('fold','gb','policy','full','mixed'))
    if opt.trace:
        require(compress(replay(opt.trace,block_bytes))==(hist,slots),'route replay differs from aggregate data')
    write(list(summaries(hist,slots,block_bytes)))


if __name__ == '__main__':
    main()
