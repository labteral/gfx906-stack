"""Measure draft truncation tradeoffs in verified 131 sessions, without replaying text."""
import csv
import sys
from collections import Counter
from pathlib import Path

from maya_resume import DATA, requests, measure
from maya_cache_replay import require

OUT = DATA / 'maya-draft-trim.csv'
TASKS = ('A1', 'B1')
SOURCES = ('lookup', 'dspark')
CUTS = (0, 60, 70, 80, 90)


def totals(task):
    key = ('131', task, 'solo')
    req = requests()[key]
    with (DATA / 'maya-decode.csv').open() as f:
        spans = [r for r in csv.DictReader(f) if (r['run'], r['task'], r['arm']) == key]
    selected = {r['request']:measure(r) for r in req if measure(r)[0] >= 32}
    n = sum(n for n, rate in selected.values())
    elapsed = sum(n/rate for n, rate in selected.values())
    rows = sum(int(r['verified']) for r in spans if int(r['request']) in selected)
    return spans, selected, n, elapsed, rows


def trim(v, k, conf, cut):
    stop = next((i for i in range(v) if conf[i] < cut / 100), v) if cut else v
    return max(0, k-stop), v-max(k, stop)


def extract(root):
    for task in TASKS:
        spans, selected, *_ = totals(task)
        stats = Counter()
        counts = Counter()
        path = root / ('live131-' + task[0] + '-solo') / 'rounds.tsv'
        with path.open() as f:
            for tag, _, source, made, offered, kept, c in list(csv.reader(f, delimiter='\t'))[1:]:
                if tag == 'r1':
                    continue
                i = int(tag[1:])-2
                v, k = int(offered), int(kept)
                require(0 <= i < len(spans) and source in SOURCES and 0 <= k <= v <= int(made), 'round')
                counts[i,'kept'] += k
                counts[i,'offered'] += v
                if int(spans[i]['request']) not in selected:
                    continue
                conf = list(map(float,c.split(','))) if source == 'dspark' and v else []
                require(source == 'lookup' or len(conf) >= v, 'missing confidence')
                for cut in CUTS if source == 'dspark' else (0,):
                    good, bad = trim(v, k, conf, cut)
                    for name, value in zip(FIELDS, (v, k, int(k<v), good, bad, int(good>0))):
                        stats[source,cut,name] += value
        for i, span in enumerate(spans):
            for col in ('kept','offered'):
                require(counts[i,col] == int(span[col]), 'span mismatch')
        for src in SOURCES:
            for cut in CUTS if src == 'dspark' else (0,):
                yield dict(task=task, source=src, cutoff=cut,
                           **{name:stats[src,cut,name] for name in FIELDS})


FIELDS = ('offered','kept','rejections','lost_kept','avoided_rejected','shortened_prefixes')


def check(data):
    require(trim(4,2,[.9,.8,.6,.7],80) == (0,2), 'threshold equality')
    require(trim(4,2,[.9,.7,.9,.9],80) == (1,2), 'truncate prefix')
    require(trim(4,1,[.9,.9,.9,.6],80) == (0,1), 'tail')
    with (DATA / 'maya-draft-sources.csv').open() as f:
        refs = list(csv.DictReader(f))
    require(len(data) == len(TASKS)*(len(CUTS)+1), 'coverage')
    for task in TASKS:
        _, _, n, elapsed, rows = totals(task)
        rejected = tails = 0
        for src in SOURCES:
            group = [r for r in data if r['task'] == task and r['source'] == src]
            require(tuple(int(r['cutoff']) for r in group) == (CUTS if src=='dspark' else (0,)), 'cutoffs')
            expected = [sum(int(r[src+'_'+c]) for r in refs if r['task']==task and
                            r['arm']=='solo' and r['run']=='131') for c in ('offered','kept')]
            last = (0,0,0)
            for r in group:
                v,k,miss,good,bad,short = (int(r[f]) for f in FIELDS)
                require([v,k] == expected and 0 <= miss == int(group[0]['rejections']) <= v-k, 'source')
                require(0 <= short <= good <= k and 0 <= bad <= v-k and
                        all(a <= b for a,b in zip(last,(good,bad,short))), 'prefix counts')
                require(int(r['cutoff']) or not (good or bad or short), 'control')
                last = good,bad,short
            rejected += v-k
            tails += v-k-miss
        print(task, 'rows', rows, 'all rejects', rejected, 'post-mismatch', tails,
              'constant row rate scenarios', *(round(n/elapsed*rows/(rows-x),3)
              for x in (0,tails,rejected)), 'ms/row at 30',round(1000*n/(30*(rows-rejected)),3),
              file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv)==2:
        data = list(extract(Path(sys.argv[1])))
    else:
        with OUT.open() as f:
            data = list(csv.DictReader(f))
    check(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
