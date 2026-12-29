#!/usr/bin/env python3
"""Replay a slower expert forecast cadence on the two development intervals."""
import argparse
from collections import Counter
from itertools import repeat
import mmap
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import STRIDE, shortlists, signals, size
from maya_policy_replay import Work, load, write
from maya_value187 import BANDS, FITS, TABLE as REFERENCE, cost, totals

TABLE = REFERENCE.with_name('maya-cadence197.csv')
METRICS = ('layer_rows','host','pulls','planned_bytes','cpu_picks','split_us')


def ticks(widths, period):
    done, prev = 0, -1
    for t, width in enumerate(widths):
        require(1 <= width <= 16 and period > 0, 'invalid position clock')
        # A window is indivisible. A wide one can cross multiple refresh boundaries.
        if done//period != prev:
            last, prev = t, done//period
        yield last
        done += width


def forecast(group, choices):
    # Split the expensive successor votes from the cheap one- and four-window histories.
    fast = signals(group, repeat((),len(group)))
    current, stored = [], []
    for (scores,unit), (live,one) in zip(signals(group,choices),fast,strict=True):
        require(one == 1, 'unexpected short-history scale')
        current.append(live)
        stored.append(([v-unit*l for v,l in zip(scores,live,strict=True)],unit))

    def schedule(marks):
        def rank(t,e,f,last=None):
            # LFU32, hits, available slots and the actual transfer split always stay current.
            votes,unit = stored[marks[t]]
            return votes[e]+(current[t][e]+f)*unit
        return rank
    return schedule


class Sample(Work):
    def score(self, candidates, planned):
        super().score(candidates,planned)
        self.work[BANDS[int(self.windows[self.t][0]>6)]] += cost(self.blob,len(candidates))


def replay(headers, windows):
    rows = []
    for name,lo,hi in FITS:
        test = [w[lo:hi] for w in windows]
        lists = list(shortlists(test))
        widths = [w[0] for w in test[0]]
        marks = {p:list(ticks(widths,p)) for p in (1,8)}
        counts = {(p,b):Counter() for p in marks for b in BANDS}
        for layer,h in enumerate(headers):
            group = test[layer]
            plan = forecast(group,[row[layer//STRIDE] for row in lists])
            for period,times in marks.items():
                rank = plan(times)
                probe = Sample(group,size(layer))
                probe.work = Counter()
                m,p,a = replay_layer(h,group,size(layer),'lfu',32,True,
                                     probe=probe,retention=rank,promote=rank)
                require(a <= p <= m, 'landing budget')
                for band in BANDS:
                    n,host,pulled,cpu = probe.groups[0,band]
                    counts[period,band].update(layer_rows=n,host=host,pulls=pulled,planned_bytes=pulled*size(layer),
                                               cpu_picks=cpu,split_us=probe.work[band])
        for (period,band),result in counts.items():
            at = [i for i,w in enumerate(widths) if BANDS[int(w>6)] == band]
            rows.append(dict(fold=name,period=period,widths=band,windows=len(at),
                             updates=sum(marks[period][i]==i for i in at),**result))
    return rows


def summary(rows, fold, period):
    return sum((Counter({k:v for k,v in row.items() if k not in ('fold','widths','period')})
                for row in rows if row['fold']==fold and row['period']==period), Counter())


def check(rows):
    require(list(ticks([1,1,6,16,2,6,1],8)) == [0,0,0,3,4,4,6], 'boundary order')
    ref = load(REFERENCE)
    by = {(r['fold'],r['period'],r['widths']):r for r in rows}
    require(len(by) == len(rows) == 8, 'table inventory')
    for fold,lo,hi in FITS:
        for band in BANDS:
            base, trial = (by[fold,p,band] for p in (1,8))
            expected = totals([r for r in ref if r['fold']==fold and r['policy']=='votes' and r['widths']==band])
            require(all(base[k] == expected[k] for k in METRICS), 'per-window control drift')
            require(trial['windows'] == base['windows'] == base['updates'] and
                    0 <= trial['updates'] <= trial['windows'], 'forecast count')
            require(base['layer_rows'] == trial['layer_rows'] and trial['layer_rows']%LAYERS == 0, 'row counts')
            for r in (base,trial):
                limit = r['layer_rows']*6
                require(0 <= r['pulls'] <= r['host'] <= limit and
                        r['host']-r['pulls'] <= r['cpu_picks'] <= limit-r['pulls'], 'expert accounting')
                require(IQ1*r['pulls'] <= r['planned_bytes'] <= IQ2*r['pulls'] and
                        (r['planned_bytes']-IQ1*r['pulls'])%(IQ2-IQ1)==0, 'weight format')
        a,b = (summary(rows,fold,p) for p in (1,8))
        require(a['windows'] == hi-lo and 0 < b['updates'] < a['updates'], 'widths')
        require(all(b[k] > a[k] for k in METRICS[1:]), 'revisit rejection')


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path)
    parser.add_argument('--csv',action='store_true')
    args = parser.parse_args()
    if args.trace:
        with args.trace.open('rb') as src, mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as data:
            headers,windows,_ = read_trace(data,development=True)
        rows = replay(headers,windows)
    else:
        rows = load(TABLE)
    check(rows)
    if args.csv:
        write(rows)
        return
    require(rows == load(TABLE),'replay drift')
    for fold,_,_ in FITS:
        a,b = (summary(rows,fold,p) for p in (1,8))
        delta = (b['split_us']-a['split_us'])/(a['updates']-b['updates'])
        print(fold, b['updates'],'updates, break-even %.2f model us per skipped forecast'%delta)


if __name__ == '__main__':
    main()
