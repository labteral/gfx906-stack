#!/usr/bin/env python3
"""Model two isolated CPU projections in row units and bound coverage using public counts."""
import argparse
import csv
from hashlib import sha256
from heapq import heapify, heapreplace
import sys

sys.dont_write_bytecode = True
import maya_fan270 as fan
from maya_cpu_offline import DATA, require
from maya_bands313 import PATCH

WORKERS = 15
SIZES = {'gate-up':2304,'down':5120}
POLICIES = ('stock','wave','bands313')


def wave(rows,unit):
    # The pinned CPU helper minimizes waves x row width and breaks ties toward larger jobs.
    def key(r):
        jobs = (rows+r-1)//r
        return (jobs+WORKERS-1)//WORKERS*r,-r
    return min(range(unit,97,unit),key=key)


def bands(phase,policy):
    n = SIZES[phase]
    unit = 4 if phase=='gate-up' else 8
    if policy=='wave':
        r = wave(n,unit)
        jobs = [min(r,n-i) for i in range(0,n,r)]
    elif policy=='stock':
        jobs = [64]*(n//64)
    elif policy=='bands313':
        jobs = [96]*15+[32]*27 if phase=='gate-up' else [112]*30+[64]*27+[32]
    else:
        raise ValueError('unknown schedule')
    require(sum(jobs)==n and all(0<x<=112 and x%unit==0 for x in jobs), 'row coverage')
    return jobs


def finish(jobs,fee,speeds,start):
    """Integer hundredths of one nominal row. Earlier worker index breaks ties."""
    free = [(t*100,i) for i,t in enumerate(start)]
    heapify(free)
    for width in jobs:
        t,i = free[0]
        heapreplace(free,(t+speeds[i]*width+100*fee,i))
    return max(free)[0]


def model():
    zero = [0]*WORKERS
    normal = [100]*WORKERS
    profiles = {'equal':(normal,zero),'one-slower':([150]+normal[1:],zero),
                'mixed':([90]*7+[100]+[110]*7,zero),'late':(normal,[64]+zero[1:])}
    for phase in SIZES:
        plans = [bands(phase,key) for key in POLICIES]
        for profile,(speeds,start) in profiles.items():
            for fee in (0,1,4):
                means = []
                for jobs in plans:
                    total = sum(finish(jobs,fee,speeds[j:]+speeds[:j],start[j:]+start[:j])
                                for j in range(WORKERS))
                    means.append(total/(100*WORKERS))
                a,b,c = means
                yield dict(phase=phase,workers=WORKERS,profile=profile,fee_rows=fee,
                           stock_jobs=len(plans[0]),wave_jobs=len(plans[1]),bands_jobs=len(plans[2]),
                           stock_rows=f'{a:.3f}',wave_rows=f'{b:.3f}',bands_rows=f'{c:.3f}',
                           change_from_stock_pct=f'{100*(c/a-1):.3f}',
                           change_from_wave_pct=f'{100*(c/b-1):.3f}')


def coverage():
    source = fan.load()
    fan.audit(source)
    for fold in ('dev1','dev2','held'):
        for width in ('1','2-6','1-6'):
            rows = [r for r in source if r['fold']==fold and r['layout']!='empty' and
                    (r['band']==width or width=='1-6')]
            active = sum(r['visits'] for r in rows)
            groups = sum(r['groups'] for r in rows)
            match = [r for r in rows if r['layout']=='fan-1']
            require(all(r['groups']==r['visits']==r['picks']==r['singletons'] for r in match),
                    'not a one-expert singleton')
            one,two = [sum(r['visits'] for r in match if r['blob']==blob) for blob in (fan.IQ1,fan.IQ2)]
            hits = one+two
            yield dict(fold=fold,widths=width,active_calls=active,expert_groups=groups,iq1=one,iq2=two,
                       matched_calls=hits,matched_pct=f'{100*hits/active:.3f}',jobs_avoided_max=16*hits,
                       groups_pct=f'{100*hits/groups:.3f}')


def check():
    require(sha256(PATCH.read_bytes()).hexdigest() ==
            '13d5d80c6c1609d63fd3ae23ec3f8715f909423759a5735d954c62779471c097', 'changed patch')
    require(sha256((DATA/'maya-bands313-linux.csv').read_bytes()).hexdigest() ==
            '2b9f0a6ec45bcd5efc7bf5d32f4b156957e88791af26542cac90f9cb024a75f4', 'changed Linux link table')
    require([1+sum(len(bands(p,k)) for p in SIZES) for k in POLICIES]==[117,686,101], 'wrong jobs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage',action='store_true')
    opt = parser.parse_args()
    check()
    result = list(coverage() if opt.coverage else model())
    writer = csv.DictWriter(sys.stdout,fieldnames=result[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
