"""Reallocate equal-size expert slots using independent HIP samples or training misses.

Run with route71.bin to regenerate the aggregate CSV. Without it, validate
the published budget, allocations, stage inputs and held-out totals.
"""
import csv
import statistics
import sys
from pathlib import Path

from maya_cache_replay import DATA, IQ1, IQ2, LAYERS, MIXED, read_trace, replay_layer, require

TABLE = DATA.with_name('maya-layer-budget.csv')
LAY = range(LAYERS)
POLICIES = ('original', 'front', 'wait_a1', 'wait_b1', 'reuse')
STEP = 4


def waits(task):
    groups = [[] for _ in LAY]
    with DATA.with_name(f'maya-stages-114-{task}-solo.csv').open() as f:
        for r in csv.DictReader(f):
            if r['phase'] == 'decode':
                groups[int(r['layer'])].append(float(r['wait_ms']) * 1000 / int(r['width']))
    return [round(statistics.mean(group), 4) for group in groups]


def allocate(base, policy, gain, cost, a, b):
    result = base.copy()
    for fmt in (IQ1, IQ2):
        layers = [i for i in LAY if size(i) == fmt]
        k = len(layers) // 4
        if policy == 'reuse':
            # Optimize paired moves using training pull counts. Never move a
            # slot twice or accept a pair that increases the training cost.
            for _ in range(k):
                delta, i, j = max((gain[i] - cost[j], i, j)
                                  for i in layers for j in layers if i != j)
                if delta <= 0:
                    break
                result[i] += STEP
                result[j] -= STEP
                layers.remove(i)
                layers.remove(j)
        elif policy != 'original':
            scores = {'front': [-i for i in LAY], 'wait_a1': a, 'wait_b1': b}[policy]
            order = sorted(layers, key=lambda i: (-scores[i], i))
            for i, j in zip(order[:k], order[-k:]):
                result[i] += STEP
                result[j] -= STEP
    require(min(result) > 0 and sum(result) == sum(base) == 767, 'slot budget')
    require(sum(size(i)*(result[i]-base[i]) for i in LAY) == 0, 'byte budget')
    return result


def size(i):
    return IQ2 if i in MIXED else IQ1


def replay(path):
    headers, windows, _ = read_trace(path.read_bytes())
    base = [len(h)-1 for h in headers]
    cut = len(windows[0]) // 2
    rows = sum(w for w, _, _ in windows[0][cut:])
    data = []
    for i in LAY:
        item = dict(layer=i, slots=base[i], test_rows=rows)
        for tag, part in [('train', windows[i][:cut]), ('test', windows[i][cut:])]:
            for label, change in [('less', -STEP), ('base', 0), ('more', STEP)]:
                h, p, _ = replay_layer(headers[i], part, size(i), 'lfu', 32, True, base[i]+change)
                item[f'{tag}_{label}_pulls'] = p
                if tag == 'test':
                    item[f'{tag}_{label}_host'] = h
        data.append(item)
    return data


def summarize(data):
    require([r['layer'] for r in data] == list(LAY), 'layer order')
    rows = data[0]['test_rows']
    require(rows > 0 and all(r['test_rows'] == rows for r in data), 'test rows')
    base = [r['slots'] for r in data]
    gain = [r['train_base_pulls'] - r['train_more_pulls'] for r in data]
    cost = [r['train_less_pulls'] - r['train_base_pulls'] for r in data]
    a, b = waits('a1'), waits('b1')
    for policy in POLICIES:
        budget = allocate(base, policy, gain, cost, a, b)
        host = link = moved = 0
        for i, r in enumerate(data):
            diff = budget[i] - base[i]
            moved += max(diff, 0)
            label = {-STEP:'less', 0:'base', STEP:'more'}[diff]
            h, p = (r[f'test_{label}_{field}'] for field in ('host','pulls'))
            require(0 <= p <= h, 'miss counts')
            host += h * size(i)
            link += p * size(i)
        print(f'{policy:10} {rows} rows  {moved:2} moved  {host/rows/1e6:.3f} host MB/row  {link/rows/1e6:.3f} PCIe MB/row',
              file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        data = replay(Path(sys.argv[1]))
    else:
        with TABLE.open() as f:
            data = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    summarize(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
