#!/usr/bin/env python3
"""Replay draft routing as a causal signal for retaining experts in VRAM."""
import argparse
from collections import Counter, defaultdict, deque
from heapq import nlargest
import mmap
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, replay_layer, require
from maya_policy import DECAY, HISTORY, Matcher, NEIGHBORS, SCALE, STRIDE, mask, ranking, shortlists, size
from maya_policy_replay import BLOCK, FOLDS, load, write
from maya_context198 import TABLE as CONTROL, Observe, totals

TABLE = CONTROL.with_name('maya-draft306.csv')
TIMES = CONTROL.with_name('maya-draft306-cpu.csv')
MODES = ('votes', 'early', 'mix')


class Draft:
    """Only one complete three-layer, five-position draft can supply the next key."""
    def __init__(self):
        self.keys = []
        self.pending = []

    def visit(self, layer, width, ids):
        require(layer == LAYERS + len(self.pending) % 3 and 1 <= width <= 16 and len(ids) == width*3,
                'draft order or width')
        require(all(0 <= e < 128 for e in ids) and
                all(len(set(ids[i:i+3])) == 3 for i in range(0, len(ids), 3)), 'invalid draft picks')
        self.pending.append(mask(set(ids)) if width == 5 else 0)

    def start(self):
        require(len(self.pending) % 3 == 0, 'unfinished draft at trunk boundary')
        key = 0
        if len(self.pending) == 3 and all(self.pending):
            key = sum(bits << (128*i) for i, bits in enumerate(self.pending))
        self.keys.append(key)
        self.pending.clear()


def choices(groups, keys, mode):
    """Match only visits with three completed successors in the current fold."""
    require(mode in MODES and len(groups) == LAYERS, 'policy or geometry')
    if mode == 'votes':
        yield from shortlists(groups)
        return
    past = deque(maxlen=HISTORY)
    matchers = [Matcher() for _ in groups[::STRIDE]]
    for key, *current in zip(keys, *groups[::STRIDE], strict=True):
        signals = []
        for j, earlier in enumerate(past):
            if j >= len(past)-len(DECAY):
                break
            if key and earlier:
                signals.append(2*SCALE*(key & earlier).bit_count() // (key.bit_count()+earlier.bit_count()))
            else:
                signals.append(None)
        context, lists = None, []
        for block, (_, counts, _) in enumerate(current):
            context, best = matchers[block].visit(counts, context)
            if key and (mode == 'mix' or block == 0):
                adjusted = [(3*a+b)//4 if b is not None else a for a,b in zip(context,signals,strict=True)]
                if mode == 'early':
                    context = adjusted
                top = nlargest(NEIGHBORS, ((s,j) for j,s in enumerate(adjusted) if s))
                best = tuple((j,s**4) for s,j in top)
            lists.append(best)
        yield lists
        past.append(key)


def evaluate(headers, groups, keys, fold, mode):
    lists = list(choices(groups, keys, mode))
    counts = defaultdict(Counter)
    for layer, header in enumerate(headers):
        group, blob = groups[layer], size(layer)
        rank = ranking(group, (row[layer//STRIDE] for row in lists))
        probe = Observe(group, blob)
        probe.work = Counter()
        missed, planned, admitted = replay_layer(header, group, blob, 'lfu', 32, True, probe=probe,
                                                retention=rank, promote=rank)
        require(admitted <= planned <= missed, 'landing budget')
        for k, (n, host, pulled, cpu) in probe.groups.items():
            counts[k].update(layer_rows=n, host=host, pulls=pulled, planned_bytes=pulled*blob,
                             cpu_picks=cpu, split_us=probe.work[k])
    for (block, band), result in sorted(counts.items()):
        region = slice(block*BLOCK,(block+1)*BLOCK)
        subset = [key for key,(n,_,_) in zip(keys[region],groups[0][region],strict=True)
                  if (n <= 6) == (band == '1-6')]
        yield dict(fold=fold, block=block, widths=band, policy=mode, **result,
                   windows=len(subset), keys=sum(map(bool,subset)))


def replay(headers, windows, keys):
    for fold, lo, hi in FOLDS:
        group = [rows[lo:hi] for rows in windows]
        for mode in MODES:
            if mode == 'early' and fold == 'held':
                continue
            yield from evaluate(headers, group, keys[lo:hi], fold, mode)
            print(fold, mode, 'checked', file=sys.stderr, flush=True)


def read(path):
    drafts = Draft()
    with path.open('rb') as src, mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as data:
        headers, windows, _ = read_trace(data, draft_observer=drafts)
    require(len(drafts.keys) == len(windows[0]) and not drafts.pending, 'unpaired draft route')
    return headers, windows, drafts.keys


def examples():
    # The same expert number in the three draft layers must occupy three bits.
    d = Draft()
    for layer in range(40,43):
        d.visit(layer, 5, (0,1,127)*5)
    d.start()
    d.start()
    for width in (5,5,4):
        for layer in range(40,43):
            d.visit(layer, width, (2,3,4)*width)
        if width == 4 or len(d.pending) == 6:
            d.start()
    require(d.keys == [sum(mask((0,1,127)) << (128*i) for i in range(3)), 0, 0, 0],
            'draft mask, reset or width fallback')
    for layer, ids in ((41, (0,1,2)), (40, (0,0,1)), (40, (0,1,128)), (40, (1,2))):
        try:
            Draft().visit(layer, 1, ids)
        except ValueError:
            continue
        raise AssertionError('malformed key accepted')
    d.visit(40, 1, (0,1,2))
    try:
        d.start()
    except ValueError:
        pass
    else:
        raise AssertionError('partial key accepted')

    group = [(1, dict.fromkeys(range(6),1), 0)]*8
    groups = [group]*LAYERS
    votes = list(shortlists(groups))
    keys = [1,2,4,0,0,1,0,1]
    require(list(choices(groups,[0]*8,'mix')) == votes, 'missing drafts changed scores')
    new = list(choices(groups,keys,'mix'))
    require(new[:5] == votes[:5] and new[6] == votes[6] and new[5][0] == new[5][-1] ==
            ((0,1024**4),(1,768**4)), 'tie, match or missing key handling')
    require(new[5][-1] != list(choices(groups,keys,'early'))[5][-1], 'early mode did not decay')
    require(new[:6] == list(choices(groups, keys[:6]+[8,16], 'mix'))[:6], 'future draft affected a score')


def summary(rows, fold, mode, block=None, band=None):
    sub = [r for r in rows if r['fold']==fold and r['policy']==mode and
           (block is None or r['block']==block) and (band is None or r['widths']==band)]
    require(sub, 'missing policy or fold')
    t = totals(sub)
    for k in ('windows','keys'):
        t[k] = sum(r[k] for r in sub)
    return t


def check(rows):
    controls = {(r['fold'], r['block'], r['widths']):r for r in load(CONTROL) if r['policy']=='votes'}
    by = {(r['fold'], r['block'], r['widths'], r['policy']):r for r in rows}
    expected = {(*k,mode) for k in controls for mode in MODES if k[0]!='held' or mode!='early'}
    require(len(rows) == len(by) == 22 and by.keys() == expected, 'draft inventory')
    for key, original in controls.items():
        ref = by[key+('votes',)]
        require(all(ref[k] == v for k,v in original.items()), 'original voting baseline changed')
        for mode in MODES:
            r = by.get(key+(mode,))
            if not r:
                continue
            n,p,h = r['windows'],r['pulls'],r['host']
            low,high = (1,6) if r['widths']=='1-6' else (7,16)
            require(all(r[k] == ref[k] for k in ('layer_rows','windows','keys')) and
                    0 <= r['keys'] <= n and low*n*LAYERS <= r['layer_rows'] <= high*n*LAYERS,
                    'missing windows or keys')
            require(0 < p <= h <= 6*r['layer_rows'] and h-p <= r['cpu_picks'] <= 6*r['layer_rows']-p and
                    IQ1*p <= r['planned_bytes'] <= IQ2*p and (r['planned_bytes']-IQ1*p) % (IQ2-IQ1) == 0 and
                    r['split_us'] > 0, 'work or transfer accounting')
    for (fold,lo,hi), count in zip(FOLDS,(502,578,1698),strict=True):
        a,b = (summary(rows,fold,m) for m in ('votes','mix'))
        require(a['keys'] == count and a['windows'] == hi-lo and
                all(summary(rows,fold,'votes',i)['windows'] == BLOCK for i in range((hi-lo)//BLOCK)), 'fold census')
        require(all(b[k] < a[k] for k in ('planned_bytes','cpu_picks','split_us')), 'mix comparison')
    require(summary(rows,'dev2','early')['planned_bytes'] > summary(rows,'dev2','votes')['planned_bytes'],
            'development rejection')
    a,b = (summary(rows,'held',mode) for mode in ('votes','mix'))
    require(tuple(a[k]-b[k] for k in ('pulls','planned_bytes','cpu_picks','split_us')) ==
            (97,741242880,305,92498), 'final aggregate')
    require(summary(rows,'held','mix',1)['split_us']-summary(rows,'held','votes',1)['split_us'] == 22863,
            'middle block slowdown')


def timing():
    from statistics import median
    rows = load(TIMES)
    require(len(rows) == 24, 'incomplete timing')
    for i, r in enumerate(rows):
        p = i//2+1
        require(r['pair'] == p and r['policy'] == ('votes','mix')[(p+i)%2] and
                r['windows'] == 3*BLOCK and min(r['wall_ns'],r['thread_ns']) > 0, 'paired run')
    for metric in ('wall_ns','thread_ns'):
        a,b = ([r[metric]/1000/r['windows'] for r in rows if r['policy']==m] for m in ('votes','mix'))
        diff = [y-x for x,y in zip(a,b,strict=True)]
        require(min(diff)>0 and [round(median(v),2) for v in (a,b,diff)] == [92.48,99.36,6.85],
                'recorded CPU timings')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--trace',type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--timing',action='store_true')
    modes.add_argument('--synthetic',action='store_true')
    args = parser.parse_args()
    if args.timing and not args.trace:
        parser.error('--timing requires --trace')
    if args.trace and args.synthetic:
        parser.error('--synthetic uses generated inputs only')
    rows = load(TABLE)
    examples()
    check(rows)
    timing()
    if args.synthetic:
        from maya_draft306_cpu import benchmark
        from maya_policy_cpu_test import synthetic
        data = synthetic()
        keys = [0 if i%7 == 0 else sum(1 << (128*k+(i*(1+k))%128) for k in range(3))
                for i in range(len(data[0]))]
        benchmark(data, keys, timed=False)
    elif args.trace:
        headers, windows, keys = read(args.trace)
        if args.timing:
            from maya_draft306_cpu import benchmark
            return benchmark(windows, keys)
        require(list(replay(headers,windows,keys)) == rows, 'routing replay changed')
        return write(rows)
    print('PASS  draft routing masks, causal voting, split costs and paired CPU times')


if __name__ == '__main__':
    main()
