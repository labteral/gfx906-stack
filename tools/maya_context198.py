#!/usr/bin/env python3
"""Compare causal expert matching with an extra window or the last routed row."""
import argparse
from collections import Counter, defaultdict, deque
from heapq import nlargest
import mmap
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import DECAY, HISTORY, NEIGHBORS, SCALE, STRIDE, mask, ranking, shortlists, size
from maya_policy_replay import BLOCK, BLOCKS_CSV, FOLDS, Work, load, write
from maya_value187 import BANDS, cost

TABLE = BLOCKS_CSV.with_name('maya-context198.csv')
METRICS = ('layer_rows','host','pulls','planned_bytes','cpu_picks','split_us')


class Match:
    def __init__(self, mode):
        self.mode = mode
        self.past = deque(maxlen=HISTORY)
        self.previous = []
        self.step = 0

    def visit(self, picks, context):
        query, tail = mask(set(picks)), mask(picks[-6:])
        n = query.bit_count()
        raw, scores = [], []
        for j,(bits,k,last) in enumerate(self.past):
            if j >= len(self.past)-len(DECAY):
                break
            value = (2*SCALE*(query&bits).bit_count())//(n+k)
            raw.append(value)
            if self.mode == 'pair':
                # Previous scores compare t-1 with j-1. After rollover the
                # window at old index j is the predecessor of new index j.
                before = j-int(self.step<=HISTORY)
                value = (3*value+self.previous[before])//4 if before >= 0 else 0
            elif self.mode == 'last':
                end = SCALE*(tail&last).bit_count()//6
                value = (3*value+end)//4
            if context is not None:
                value = (3*context[j]+value)//4
            scores.append(value)
        self.past.append((query,n,tail))
        self.previous = raw
        self.step += 1
        best = nlargest(NEIGHBORS, ((s,j) for j,s in enumerate(scores) if s))
        return scores,tuple((j,s**4) for s,j in best)


def choices(ordered, mode):
    require(mode in ('pair','last','votes'), 'unknown policy')
    sampled = ordered[::STRIDE]
    matchers = [Match(mode) for _ in sampled]
    for current in zip(*sampled,strict=True):
        context = None
        lists = []
        for matcher,(_,picks,_) in zip(matchers,current,strict=True):
            context,best = matcher.visit(picks,context)
            lists.append(best)
        yield lists


class Observe(Work):
    def score(self,candidates,planned):
        super().score(candidates,planned)
        key = self.t//BLOCK, BANDS[int(self.windows[self.t][0]>6)]
        self.work[key] += cost(self.blob,len(candidates))


def replay_policy(headers, groups, lists, ranker=ranking):
    """Keep the original slot allocation, planner and per-width accounting."""
    counts = defaultdict(Counter)
    for layer,(header,group) in enumerate(zip(headers,groups,strict=True)):
        blob = size(layer)
        rank = ranker(group,(row[layer//STRIDE] for row in lists))
        probe = Observe(group,blob)
        probe.work = Counter()
        m,p,a = replay_layer(header,group,blob,'lfu',32,True,
                             probe=probe,retention=rank,promote=rank)
        require(a <= p <= m, 'landing budget')
        _,misses,pulls,_ = map(sum,zip(*probe.groups.values()))
        require((m,p) == (misses,pulls), 'planner accounting')
        for key,(n,host,pulled,cpu) in probe.groups.items():
            counts[key].update(layer_rows=n,host=host,pulls=pulled,planned_bytes=pulled*blob,
                               cpu_picks=cpu,split_us=probe.work[key])
    return counts


def replay(headers, windows):
    for name,lo,hi in FOLDS:
        ordered = [w[lo:hi] for w in windows]
        groups = [[(n,Counter(ids),m) for n,ids,m in group] for group in ordered]
        for mode in ('votes','last','pair'):
            if mode == 'pair' and name == 'held':
                continue
            lists = list(choices(ordered,mode))
            if mode == 'votes':
                require(lists == list(shortlists(groups)), 'control shortlist drift')
            counts = replay_policy(headers,groups,lists)
            for (block,band),result in sorted(counts.items()):
                yield dict(fold=name,block=block,widths=band,policy=mode,**result)


def totals(rows):
    return Counter({k:sum(r[k] for r in rows) for k in METRICS})


TIMES = TABLE.with_name('maya-context198-cpu.csv')


def examples():
    # Key 0 has no predecessor. Key 1 shares all six picks with its predecessor.
    a,b = tuple(range(6)),tuple(range(6,12))
    matchers = [Match(mode) for mode in ('votes','last','pair')]
    for picks in (a+b,b+a,a,a,b,a+b):
        base,end,prev = [m.visit(picks,None)[0] for m in matchers]
    require(base == [1024,1024] and end == [1024,768] and prev == [0,938],
            'missing or incorrectly aligned position')
    # Compare against a literal chronological two-window match through rollover.
    ring = Match('pair')
    visits = [a if i%3 else b for i in range(HISTORY+3)]
    for i,ids in enumerate(visits):
        scores,_ = ring.visit(ids,None)
        if i >= HISTORY-1:
            expected = []
            for j in range(max(0,i-HISTORY),i-len(DECAY)):
                d = 3*int(ids==visits[j])+int(visits[i-1]==visits[j-1])
                expected.append(256*d if j else 0)
            require(scores == expected,'pair rollover')


def check(rows):
    examples()
    from maya_cadence197 import TABLE as CADENCE
    baseline = [r for r in load(BLOCKS_CSV) if r['policy']=='votes']
    reference = {(r['fold'],r['widths']):r for r in load(CADENCE) if r['period']==1}
    by = {(r['fold'],r['block'],r['widths'],r['policy']):r for r in rows}
    keys = {(r['fold'],r['block'],r['widths']) for r in baseline}
    require(len(rows) == len(by) == 22, 'replay inventory')
    for key in keys:
        fold,block,band = key
        a = by[key+('votes',)]
        src = [r for r in baseline if (r['fold'],r['block'],r['widths'])==key]
        require(len(src)==2 and a['layer_rows']==LAYERS*src[0]['rows']==LAYERS*src[1]['rows'] and
                a['planned_bytes']==sum(r['pulls']*r['blob'] for r in src) and
                all(a[k]==sum(r[k] for r in src) for k in ('host','pulls','cpu_picks')), 'voting baseline')
        if fold != 'held':
            require(a['split_us']==reference[fold,band]['split_us'],'split baseline')
        for policy in (('votes','last') if fold=='held' else ('votes','last','pair')):
            r = by[key+(policy,)]
            limit = r['layer_rows']*6
            require(r['layer_rows']==a['layer_rows'] and 0 < r['pulls'] <= r['host'] <= limit and
                    r['host']-r['pulls'] <= r['cpu_picks'] <= limit-r['pulls'], 'assignment count')
            require(IQ1*r['pulls'] <= r['planned_bytes'] <= IQ2*r['pulls'] and
                    (r['planned_bytes']-IQ1*r['pulls'])%(IQ2-IQ1)==0 and r['split_us']>0, 'work accounting')
    for fold,_,_ in FOLDS:
        a,b,c = (totals([r for r in rows if r['fold']==fold and r['policy']==m])
                 for m in ('votes','last','pair'))
        if fold != 'held':
            require(b['planned_bytes'] < a['planned_bytes'] < c['planned_bytes'] and
                    all(b[k]<a[k] for k in ('cpu_picks','split_us')), 'development decision')
        else:
            require((b-a)['pulls']==52 and (a-b)['cpu_picks']==741 and
                    (b-a)['planned_bytes']==420618240 and (a-b)['split_us']==137808,'reserved decision')


def timing_check():
    import csv
    from statistics import median
    with TIMES.open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 24,'missing paired times')
    groups = {'votes':[], 'last':[]}
    for i,r in enumerate(rows):
        p = i//2+1
        require(int(r['pair'])==p and r['policy']==('votes','last')[(p+i)%2] and
                int(r['windows'])==3*BLOCK and int(r['wall_ns'])>0,'benchmark order or count')
        groups[r['policy']].append(int(r['wall_ns'])/1000/(3*BLOCK))
    diff = [b-a for a,b in zip(*groups.values(),strict=True)]
    require(min(diff)>0 and round(median(diff),2)==17.37,'published timing')
    print('Archived CPU medians %.2f and %.2f us/window, paired change %+.2f'%(
            median(groups['votes']),median(groups['last']),median(diff)),file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--csv',action='store_true')
    mode.add_argument('--timing',action='store_true')
    args = parser.parse_args()
    if args.timing and not args.trace:
        parser.error('--timing requires --trace')
    if args.trace:
        with args.trace.open('rb') as src, mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as data:
            headers,windows,_ = read_trace(data,ordered=True)
        if args.timing:
            from maya_context198_cpu import benchmark
            return benchmark(windows)
        rows = list(replay(headers,windows))
    else:
        rows = load(TABLE)
    check(rows)
    timing_check()
    if args.csv:
        return write(rows)
    require(rows==load(TABLE),'replay drift')
    print('PASS  two-window and final-row forecasts, unchanged cache budget, 12 paired passes')


if __name__ == '__main__':
    main()
