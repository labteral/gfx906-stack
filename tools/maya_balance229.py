#!/usr/bin/env python3
"""Replay warm expert placement at different hypothetical CPU and PCIe costs.

A rate of 125 means 1.25 times the work per second. Fixed setup and GPU
coefficients stay constant. The same routes feed every policy, but each plan
gets its own transfer decisions, landings and subsequent cache hits.
"""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache, partial
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, pulls, read_trace, replay_layer, require
from maya_policy import size
from maya_policy_replay import FOLDS, fixed_order, write
from maya_ring217 import DATA as RING, band, load as reference

DATA = RING.with_name('maya-balance229.csv')
KEYS = ('fold','band','blob','policy','misses')
COUNTS = ('visits','rows','admissions','cpu_picks')
RATES = {
    'control': (100,100), 'cpu80': (80,100), 'link80': (100,80),
    'cpu125': (125,100), 'link125': (100,125), 'both125': (125,125),
    'cpu150': (150,100), 'cpu200': (200,100), 'wire': (100,'wire'),
    'cpu150link125': (150,125), 'cpu200link125': (200,125),
    'cpu150wire': (150,'wire'), 'cpu200wire': (200,'wire'),
}
UNIT = 60  # exact integer units per microsecond at all rates above


@lru_cache(None)
def terms(policy, blob):
    c, oc, p, op, g = COSTS[blob]
    host, link = RATES[policy]
    require(100*UNIT % host == 0, 'inexact CPU rate')
    if link == 'wire':
        # 8 GT/s x16, 128b/130b, one direction, no protocol overhead.
        per, rem = divmod(blob*8*130*UNIT, 8000*16*128)
    else:
        per, rem = divmod(p*100*UNIT, link)
    require(rem == 0, 'inexact transfer rate')
    return c*100*UNIT//host, oc*UNIT, per, op*UNIT, g*UNIT


@lru_cache(None)
def parts(policy, blob, n, s):
    require(0 <= s <= min(n,16), 'split outside slot limit')
    c, oc, p, op, g = terms(policy,blob)
    return (oc + c*(n-s) if n>s else 0, op + p*s if s else 0, g*s)


def cost(policy, blob, n, s):
    cpu, link, tail = parts(policy,blob,n,s)
    return max(cpu,link)+tail


@lru_cache(None)
def split(policy, blob, n):
    return min(range(min(n,16)+1), key=lambda s: cost(policy,blob,n,s))


class Census:
    def __init__(self, windows, hist, fold, blob, policy):
        self.windows, self.hist = windows, hist
        self.fold, self.blob, self.policy = fold, blob, policy

    def begin(self, t, width, capacity):
        return capacity, ()

    def land(self, t, cache, past, candidates, planned, selected, displaced):
        width, counts, _ = self.windows[t]
        n = len(candidates)
        require(n <= width*6 and sum(counts.values()) == width*6, 'invalid picks')
        require(planned == split(self.policy, self.blob, n) and
                selected == candidates[:len(selected)], 'split or promotion order')
        row = self.hist[self.fold, band(width), self.blob, self.policy, n]
        row[0] += 1
        row[1] += width
        row[2] += len(selected)
        row[3] += sum(counts[e] for e in candidates[planned:])


def replay(trace, policies=RATES):
    initial, windows, _ = read_trace(trace.read_bytes())
    hist = defaultdict(lambda: [0]*len(COUNTS))
    for fold, start, end in FOLDS:
        for i, header in enumerate(initial):
            group = windows[i][start:end]
            scores = fixed_order(windows[i][:start], group)
            blob = size(i)

            def rank(t, e, f, last=None):
                return scores[t][e] + 512*f

            for policy in policies:
                view = Census(group, hist, fold, blob, policy)
                replay_layer(header, group, blob, 'lfu', 32, True, retention=rank, promote=rank,
                             layout=view, planner=partial(split, policy))
        print(fold, 'replayed', len(policies), 'independent policies', file=sys.stderr, flush=True)
    return [dict(zip(KEYS+COUNTS, (*key,*row))) for key,row in sorted(hist.items())]


def load(path=DATA):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == KEYS+COUNTS, 'unexpected columns')
        return [{k: v if k in ('fold','band','policy') else int(v) for k,v in r.items()} for r in reader]


def audit(rows):
    baseline = {(r['fold'],r['band'],r['blob']): r for r in reference()
                if r['mode'] == 'continuous' and r['policy'] == 'control'}
    bounds = {'1':(1,1), '2-6':(2,6), '7-16':(7,16)}
    keys = [tuple(r[k] for k in KEYS) for r in rows]
    require(keys == sorted(set(keys)), 'unsorted or repeated bucket')
    for blob in (IQ1, IQ2):
        require(all(split('control',blob,n) == pulls(blob,n) for n in range(97)), 'control planner drift')
    cells = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in KEYS[:3])
        policy, n, v, w, a, cpu = (r[k] for k in ('policy','misses',*COUNTS))
        require(key in baseline and policy in RATES, 'unknown split or interval')
        lo, hi = bounds[r['band']]
        require(0 <= n <= hi*6 and v > 0 and max(lo,(n+5)//6)*v <= w <= hi*v, 'inconsistent routing counts')
        s = split(policy,r['blob'],n)
        require(0 <= a <= s*v and (n-s)*v <= cpu <= min(6*w-s*v,(n-s)*w), 'invalid admissions or CPU work')
        cells[key,policy].append(r)
    for key, base in baseline.items():
        for policy in RATES:
            group = cells[key,policy]
            v,w,a,cpu = (sum(r[k] for r in group) for k in COUNTS)
            require(v == base['visits'] and w == base['rows'], 'incomplete replay')
            if policy == 'control':
                n = sum(r['visits']*r['misses'] for r in group)
                s = sum(r['visits']*pulls(r['blob'],r['misses']) for r in group)
                values = (n,s,a,cpu,total(group,policy,policy))
                require(values == (base['host'],base['pulls'],base['admissions'],base['cpu_picks'],
                                   base['split_us']*UNIT), 'mismatch with rank131 control')


def total(group, planner, rates):
    return sum(r['visits'] * cost(rates,r['blob'],r['misses'],split(planner,r['blob'],r['misses']))
               for r in group)


def summaries(rows):
    """Use the original misses to isolate reassignment, then allow cache feedback."""
    for fold, _, _ in FOLDS:
        for widths in ('1','2-6','1-6','7-16'):
            arms = defaultdict(list)
            for r in rows:
                if r['fold'] == fold and (r['band'] == widths or (widths == '1-6' and r['band'] != '7-16')):
                    arms[r['policy']].append(r)
            control = arms['control']
            base = total(control,'control','control')
            require(base > 0, 'empty reference')
            for label in RATES:
                group = arms[label]
                frozen = total(control,'control',label)
                local = total(control,label,label)
                replayed = total(group,label,label)
                unchanged = total(group,label,'control')
                require(local <= frozen, 'more expensive local optimum')
                planned = [r['visits']*split(label,r['blob'],r['misses']) for r in group]
                yield dict(fold=fold, widths=widths, policy=label,
                           visits=sum(r['visits'] for r in group), layer_rows=sum(r['rows'] for r in group),
                           misses=sum(r['visits']*r['misses'] for r in group),
                           pulls=sum(planned), pull_bytes=sum(s*r['blob'] for s,r in zip(planned,group)),
                           admissions=sum(r['admissions'] for r in group), cpu_picks=sum(r['cpu_picks'] for r in group),
                           changed=sum(r['visits'] for r in control if split(label,r['blob'],r['misses']) !=
                                       pulls(r['blob'],r['misses'])),
                           base_us=base//UNIT, frozen_us=f'{frozen/UNIT:.3f}', local_us=f'{local/UNIT:.3f}',
                           replay_us=f'{replayed/UNIT:.3f}', settings_only_us=unchanged//UNIT)


def native(maya, cxx):
    """Compare every integer split and cost with both C++ paths on the CPU."""
    import subprocess as sp
    import tempfile
    from maya_cpu_offline import TOOLS, public_tree, slice_code
    from maya_hip_build import build_env
    with tempfile.TemporaryDirectory(prefix='maya-balance-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        path, headers = public_tree(root,maya.resolve(),env,False)
        source = path.read_text()
        fixed = slice_code(source, '                    C.cost.c = iq2 ?', '                    C.rc.changes')
        require('C.rc.changes = C.rs.changes = 4;' in source and 'if (R.changes >= 4' in source,
                'review fixed costs')
        window = slice_code(source[source.index('    void lane_take_win('):],
                            '            double bt = 1e30;', '\n        }\n        signed char went[')
        (root/'fixed.inc').write_text(fixed)
        (root/'window.inc').write_text(window+'\n')
        exe = root/'probe'
        sp.run([cxx,'-std=c++20','-O2','-fno-fast-math','-Wall','-Wextra','-Werror',
                '-I',root,'-I',headers,TOOLS/'maya_balance229.cpp','-o',exe],env=env,cwd=root,check=True)
        checks = []
        for policy, (cpu,link) in RATES.items():
            for blob in (IQ1, IQ2):
                for n in range(97):
                    s = split(policy,blob,n)
                    checks.append(f'{blob} {cpu} {0 if link == "wire" else link} {n} {s} {cost(policy,blob,n,s)}')
        sp.run([exe],cwd=root,env=env,check=True,input='\n'.join(checks)+'\n',text=True,timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace',type=Path, help='verify the published histogram from the original routing capture')
    parser.add_argument('--csv',action='store_true',help='write the anonymous histogram instead of the summary')
    parser.add_argument('--maya',type=Path,help='check both pinned C++ split paths on CPU')
    parser.add_argument('--cxx',default='c++')
    opt = parser.parse_args()
    if opt.maya:
        native(opt.maya,opt.cxx)
    public = load()
    audit(public)
    rows = replay(opt.trace) if opt.trace else public
    require(rows == public, 'routing replay differs from the public histogram')
    write(rows if opt.csv else list(summaries(rows)))


if __name__ == '__main__':
    main()
