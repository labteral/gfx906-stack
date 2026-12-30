#!/usr/bin/env python3
"""Count Q8 permutations at unchanged rank131 placement. No timing model or weight copies."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, read_trace, replay_layer, require
from maya_copies231 import BANDS, COLUMNS, DATA, FOLDS, INDEX, band, fixed_order, load, size, timing, write

COUNTS = DATA.with_name('maya-share253.csv')
KEY = ('fold','band','blob')
FANOUT = tuple(f'positions_{i}' for i in range(1,7))


class Positions:
    def __init__(self, windows, blob, hist, observe=None):
        self.windows,self.blob,self.hist = windows,blob,hist
        self.observe = observe

    def begin(self,t,width,capacity):
        return capacity,()

    def land(self,t,cache,past,candidates,planned,selected,displaced):
        width,picks,_ = self.windows[t]
        counts = Counter(picks)
        cpu = set(candidates[planned:])
        require(len(cpu)==timing(self.blob,len(candidates))[0],'different CPU split')
        # A CPU group can use the reader only when its expert serves one
        # position on this visit. Different experts may use the same input.
        per_position = Counter(j//6 for j,e in enumerate(picks) if counts[e]==1 and e in cpu)
        for n in per_position.values():
            self.hist[band(width),self.blob,n] += 1
        if self.observe is not None:
            totals = Counter(j//6 for j,e in enumerate(picks) if e in cpu)
            self.observe(band(width),self.blob,len(cpu),per_position,totals)


def replay(trace, observe=None):
    headers,ordered,_ = read_trace(trace.read_bytes(),ordered=True)
    windows = [[(w,Counter(p),m) for w,p,m in layer] for layer in ordered]
    rows = []
    for fold,start,end in FOLDS:
        hist = Counter()
        for layer,header in enumerate(headers):
            group = windows[layer][start:end]
            table = fixed_order(windows[layer][:start],group)
            def rank(t,e,f,last=None):
                return table[t][e] + 512*f
            blob = size(layer)
            callback = None if observe is None else lambda *values: observe(fold,*values)
            observer = Positions(ordered[layer][start:end],blob,hist,callback)
            replay_layer(header,group,blob,'lfu',32,True,retention=rank,promote=rank,layout=observer)
        for b in BANDS:
            for blob in (IQ1,IQ2):
                counts = [hist[b,blob,n] for n in range(1,7)]
                rows.append(dict(zip(KEY+FANOUT,(fold,b,blob,*counts))))
        print(fold,'position counts replayed',file=sys.stderr,flush=True)
    return rows


def summaries(rows):
    expected = Counter()
    for r in load(DATA,INDEX+tuple(COLUMNS.values())):
        expected[r['fold'],r['band'],r['blob']] += r['all']*r['hits']
    keys = [(f,b,blob) for f,_,_ in FOLDS for b in BANDS for blob in (IQ1,IQ2)]
    require([tuple(r[k] for k in KEY) for r in rows]==keys,'unexpected buckets')
    costs = {}
    for key,r in zip(keys,rows):
        hist = [r[k] for k in FANOUT]
        require(min(hist)>=0,'negative fanout')
        groups = sum(i*n for i,n in enumerate(hist,1))
        require(groups==expected[key],'single-position CPU groups differ from trial 231')
        down = groups if r['blob']==IQ1 else 0
        # 64 output rows per job. Gate and up take 20 Q8 blocks, down takes nine.
        local = groups*2*(2304//64)*20 + down*(5120//64)*9
        shared = sum(hist)*20 + down*9
        costs[key] = (groups,down,sum(hist),sum(hist[1:]),local,shared)
    for f,_,_ in FOLDS:
        for widths in (*BANDS,'1-6'):
            bands = ('1','2-6') if widths=='1-6' else (widths,)
            values = [costs[f,b,blob] for b in bands for blob in (IQ1,IQ2)]
            groups,down,inputs,reused,before,after = map(sum,zip(*values))
            require(0<after<before and groups>=inputs>=reused,'invalid counts')
            yield dict(fold=f,widths=widths,groups=groups,full=down,inputs=inputs,reused_inputs=reused,
                       local_blocks=before,shared_blocks=after,eliminated_pct=f'{100*(before-after)/before:.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,help='verify against a local private capture')
    parser.add_argument('--counts',action='store_true',help='emit aggregate fanout only')
    args = parser.parse_args()
    rows = replay(args.trace) if args.trace else load(COUNTS,KEY+FANOUT)
    summary = list(summaries(rows))
    if args.trace and not args.counts:
        require(rows==load(COUNTS,KEY+FANOUT),'position counts changed')
    write(rows if args.counts else summary)


if __name__=='__main__':
    main()
