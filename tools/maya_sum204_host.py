#!/usr/bin/env python3
"""Check or join three native CPU runs and report medians of paired elapsed-time changes."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import require

DATA = Path(__file__).resolve().parents[1]/'docs/data/maya-sum204-host.csv'
FIELDS = ['run','down_type','width','experts','pair','control_ns','fused_ns']
KEYS = [(i,td,t,t+5,p) for i in range(1,4) for td in (19,16) for t in range(2,7) for p in range(24)]


def read(paths=()):
    require(len(paths) in (0,3),'expected three separate runs')
    rows = []
    for i,src in enumerate(paths or [DATA],1):
        with src.open() as stream:
            reader = csv.reader(stream)
            require(next(reader,None)==FIELDS[bool(paths):],'unexpected columns')
            for row in reader:
                rows.append(tuple(([i] if paths else [])+list(map(int,row))))
    validate(rows)
    return rows


def validate(rows):
    require([r[:5] for r in rows]==KEYS,'wrong order or missing pairs')
    require(all(len(r)==7 and min(r[5:])>0 for r in rows),'nonpositive or malformed timing')


def stats(rows):
    def delta(pairs):
        return 100*(median(r[6]/r[5] for r in pairs)-1)

    return (median(r[5] for r in rows)/1e6,median(r[6] for r in rows)/1e6,
            delta(rows),delta(r for r in rows if r[4]%2==0),delta(r for r in rows if r[4]%2==1),
            sum(r[6]<r[5] for r in rows),len(rows))


def report(rows):
    yield 'group,control_ms,fused_ms,paired_pct,control_first_pct,fused_first_pct,wins,pairs'
    def show(label,group):
        c,f,d,cf,ff,n,total = stats(group)
        return f'{label},{c:.3f},{f:.3f},{d:+.2f},{cf:+.2f},{ff:+.2f},{n},{total}'
    for i in range(1,4):
        yield show(f'run {i}',[r for r in rows if r[0]==i])
    for td,label in [(19,'IQ1_S'),(16,'IQ2_XXS')]:
        for t in range(2,7):
            yield show(f'{label} T{t}',[r for r in rows if r[1:3]==(td,t)])
    yield show('all',rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--join',type=Path,nargs=3,metavar='RUN')
    args = ap.parse_args()
    rows = read(args.join or ())
    if args.join:
        writer = csv.writer(sys.stdout,lineterminator='\n')
        writer.writerow(FIELDS)
        writer.writerows(rows)
    else:
        print('\n'.join(report(rows)))
