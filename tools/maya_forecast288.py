#!/usr/bin/env python3
"""Check bounded next-layer forecasts without loading a model or transferring any weights."""
import argparse
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import random
import shlex
from statistics import median
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_lead280 as lead
from maya_cache_replay import require
from maya_iq1_bench import summary as verdict
from maya_policy_replay import write

NONE = 384
POLICY = 'fixed_pages'
NAMES = ('visits','rows','host','pulls','split_us','issued','routed','used','early_bytes','wasted_bytes')


def record(src,dest,ask,state,guess,votes):
    width,extra = divmod(len(src),6)
    require(1<=width<=16 and not extra and len(src)==len(dest) and len(state)==384,'bad input geometry')
    winner = NONE if guess is None else guess
    v,r = (0,0) if guess is None else votes[guess][:2]
    return (struct.pack('<BBHII',width,int(ask),winner,v,r)+state+
            struct.pack(f'<{len(src)*2}H',*src,*dest))


class Probe:
    def __init__(self,src,dest,slack,blob,cells):
        self.src,self.dest,self.slack,self.blob,self.cells = src,dest,slack,blob,cells
        self.history=lead.History()
        self.events=[]
        self.pending=None
        self.step=0

    def predict(self,t,cache,static,past):
        require(t==self.step and self.pending is None,'event order')
        part=0
        src=()
        if self.src is not None:
            width,src,_=self.src[t]
            if width<=6:
                part=lead.prefix(self.blob,self.slack[t],POLICY)
        votes=self.history.votes(src,set()) if part else {}
        winner=lead.predict(votes,cache,static,past,POLICY)
        state=bytearray(past)
        state[static]|=128
        for e in cache:
            state[e]|=128
        self.pending=(part,winner,src,state,votes)

    def score(self,candidates,planned):
        t=self.step
        part,guess,src,state,votes=self.pending
        active=bool(part)
        if guess is None:
            part=0
        plan,elapsed,self.slack[t],debt=lead.schedule(
            self.blob,tuple(candidates),guess,part,self.slack[t],POLICY)
        require(not debt and plan.experts==tuple(candidates[:planned]),'fixed placement changed')
        width,dest,_=self.dest[t]
        if self.src is not None:
            self.events.append(record(src,dest,active,state,guess,votes))
            self.history.append(src,dest,frozenset())
        used=guess in plan.experts
        data=(1,width,len(candidates),planned,elapsed,int(guess is not None),
              int(guess in candidates),int(used),part,0 if used else part)
        self.cells[lead.band(width),self.blob].update(dict(zip(NAMES,data,strict=True)))
        self.pending=None
        self.step+=1


def capture(path,fold='held'):
    initial,windows,_=lead.read_trace(path.read_bytes(),ordered=True)
    _,start,end=next(x for x in lead.FOLDS if x[0]==fold)
    expected={(r['band'],r['blob']):r for r in lead.load() if r['fold']==fold and r['policy']==POLICY}
    parts=[]
    cells=defaultdict(Counter)
    slack=[0]*(end-start)
    for i,header in enumerate(initial):
        group=[(w,Counter(p),n) for w,p,n in windows[i][:end]]
        scores=lead.fixed_order(group[:start],group[start:])
        def rank(t,e,f,last=None):
            return scores[t][e]+512*f
        src=windows[i-1][start:end] if i else None
        probe=Probe(src,windows[i][start:end],slack,lead.size(i),cells)
        lead.replay_layer(header,group[start:],probe.blob,'lfu',32,True,
                          probe=probe,retention=rank,promote=rank)
        require(probe.step==end-start and probe.pending is None,'incomplete history')
        if i:
            parts.append(probe.events)
    require(set(cells)==set(expected) and all(c[k]==expected[key][k] for key,c in cells.items() for k in NAMES),
            'public control totals differ')
    return [ev for group in zip(*parts,strict=True) for ev in group]


def synthetic(windows=392):
    # Repeated neighborhoods, equal votes, new routes, full masks and partial masks.
    randomizer=random.Random(288)
    events=[]
    histories=[lead.History() for _ in range(39)]
    base=[tuple(randomizer.sample(range(384),12)) for _ in range(39)]
    for t in range(windows):
        width=(1,2,3,4,5,6,16,6)[t%8]
        for i,h in enumerate(histories):
            src=tuple(e for j in range(width) for e in
                      randomizer.sample(base[i] if (i+t+j)%5 else range(384),6))
            dest=tuple(e for j in range(width) for e in randomizer.sample(range(384),6))
            ask=width<=6 and bool((i+t)%7)
            state=bytearray((31*e+i+t)%33 for e in range(384))
            masked=set(range(384)) if (i+t)%31==0 else set(randomizer.sample(range(384),32))
            for e in masked:
                state[e]|=128
            votes=h.votes(src,set()) if ask else {}
            winner=lead.predict(votes,masked,-1,state,POLICY)
            events.append(record(src,dest,ask,state,winner,votes))
            h.append(src,dest,frozenset())
    return events


def pack(events):
    require(len(events)%39==0 and 0<len(events)<=39*2048,'unsupported visit count')
    return struct.pack('<II',288,len(events))+b''.join(events)


FIELDS=('fold','visits','positions','queries','proposals','state_bytes','passes',
        'bracket','before_ns','candidate_ns','after_ns')
TIMES=lead.DATA.with_name('maya-forecast288.csv')
FOLDS=tuple(f for f,_,_ in lead.FOLDS)


def run(exe,events,timed=False):
    mode='--time' if timed else '--check'
    result=sp.run([exe,mode],input=pack(events),stdout=sp.PIPE,timeout=300,check=True)
    stats,*samples=[tuple(map(int,s.split(b','))) for s in result.stdout.splitlines()]
    expected=(len(events),sum(e[0] for e in events),sum(e[1] for e in events),
              sum(struct.unpack_from('<H',e,2)[0]!=NONE for e in events),147464,8)
    require(expected==stats and len(samples)==9*int(timed),'incomplete native replay')
    require(all(len(s)==3 and min(s)>0 for s in samples),'bad native duration')
    return stats,samples


def rows(fold,stats,samples):
    return [dict(zip(FIELDS,(fold,*stats,i,*s),strict=True)) for i,s in enumerate(samples,1)]


def load(path=TIMES):
    with path.open(newline='') as stream:
        r=csv.DictReader(stream)
        require(tuple(r.fieldnames or ())==FIELDS,'forecast timing schema')
        return [{k:v if k=='fold' else int(v) for k,v in x.items()} for x in r]


def audit(data):
    folds=('synthetic',) if data and data[0]['fold']=='synthetic' else FOLDS
    require([(r['fold'],r['bracket']) for r in data]==[(f,i) for f in folds for i in range(1,10)],
            'incomplete timing brackets')
    previous={(f,k):r for f,k,r in lead.summaries(lead.load(),lead.BANDS)}
    results=[]
    for fold in folds:
        group=[r for r in data if r['fold']==fold]
        meta={tuple(r[k] for k in FIELDS[1:7]) for r in group}
        require(len(meta)==1,'changed replay')
        visits,positions,queries,issued,state,passes=meta.pop()
        require(0<issued<=queries<=visits<=positions<=16*visits and state==147464 and passes==8,
                'invalid predictor counts')
        if fold!='synthetic':
            ref=previous[fold,POLICY]
            require((visits*40,positions*40,issued)==(ref['visits']*39,ref['rows']*39,ref['issued']),
                    'wrong reference')
        times=[tuple(r[k] for k in FIELDS[-3:]) for r in group]
        status,wins,spread,_=verdict(times)
        controls=[min(a,c) for a,b,c in times]
        trial=[b for a,b,c in times]
        change=median(100*(1-b/a) for a,b in zip(controls,trial,strict=True))
        results.append(dict(fold=fold,visits=visits,positions=positions,queries=queries,proposals=issued,
            history_bytes=39*state,passes=passes,before_ms=f'{median(controls)/passes/1e6:.3f}',
            candidate_ms=f'{median(trial)/passes/1e6:.3f}',paired_reduction_pct=f'{change:.2f}',
            candidate_us_per_proposal=f'{median(trial)/passes/issued/1000:.3f}',wins=wins,
            spread_pct=f'{100*spread:.2f}',verdict=status))
    return results


def compile_check(exe,sanitize):
    flags=['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
           '-fno-omit-frame-pointer'] if sanitize else ['-O3']
    src=Path(__file__).resolve().with_suffix('.cpp')
    sp.run([*shlex.split(os.environ.get('CXX','c++')),'-std=c++20',*flags,src,'-o',exe],
           check=True,cwd=exe.parent,timeout=180)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path,help='optional local replay instead of generated routes')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--time',action='store_true',help='time nine paired brackets after checking both paths')
    mode.add_argument('--sanitize',action='store_true')
    mode.add_argument('--csv',type=Path,nargs='?',const=TIMES,help='summarize aggregate timings only')
    args=parser.parse_args()
    if args.csv:
        if args.trace:
            parser.error('choose --csv or --trace')
        write(audit(load(args.csv)))
        return
    with tempfile.TemporaryDirectory(prefix='maya-forecast288-') as name:
        exe=Path(name).resolve()/'forecast'
        compile_check(exe,args.sanitize)
        data=[]
        for fold in (FOLDS if args.trace else ('synthetic',)):
            events=capture(args.trace,fold) if args.trace else synthetic()
            stats,samples=run(exe,events,args.time)
            print(f'PASS  forecast288 {fold} visits={stats[0]} positions={stats[1]} '
                  f'queries={stats[2]} proposals={stats[3]}',file=sys.stderr)
            data.extend(rows(fold,stats,samples))
        if args.time:
            audit(data)
            write(data)


if __name__=='__main__':
    main()
