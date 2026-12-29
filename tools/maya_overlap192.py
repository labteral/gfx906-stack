#!/usr/bin/env python3
"""Replay the published 114 HIP event pairs to bound a split down transfer.

These are layer samples from one A1 and one B1 process. The split and the
amount of overlap are hypothetical. Transfer includes the host handshake.
"""
import argparse
import csv
from io import StringIO
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, require
from maya_policy import size
from maya_stages import DATA, samples

OUT = DATA/'maya-overlap192.csv'
BANDS = ((2, 3), (4, 6), (2, 6), (7, 16))
NS = 1_000_000
GATE_UP = 2 * 2_304_000
EXTRA = 20_000
SLOW = (0, 3, 5, 10)


def credit(blob, copy, work, wait, cutoff=20_000, fraction=50, efficiency=75):
    require(blob in (IQ1, IQ2) and min(copy, work, wait) >= 0 and
            0 <= fraction <= 100 and 0 <= efficiency <= 100, 'invalid overlap input')
    if cutoff is not None and wait > cutoff:
        return 0
    down = copy * (blob-GATE_UP) // blob
    return min(down, work*fraction//100) * efficiency//100


def summarize(task, rows, lo, hi):
    # All percentages use the same sum of sampled layer intervals for this task.
    elapsed = sum(sum(t) for _, _, _, t in rows)
    parts = [(size(layer), times[6], times[7], times[8])
             for _, layer, width, times in rows if lo <= width <= hi]
    count = len(parts)
    copy = sum(p for _, p, _, _ in parts)
    work = sum(e for _, _, e, _ in parts)
    bound = sum(min(p, e) for _, p, e, _ in parts)
    require(count and 0 < bound <= min(copy, work) < elapsed, 'empty or invalid band')

    def gross(**kwargs):
        return sum(credit(*p, **kwargs) for p in parts)

    gain = gross()
    require(0 <= gross(cutoff=10_000) <= gain <= gross(cutoff=50_000) <= gross(cutoff=None) <= bound,
            'non-monotone wait sensitivity')
    require(0 <= gross(fraction=33, efficiency=50) <= gain, 'invalid lower scenario')
    base = gain - EXTRA*count
    out = dict(task=task, width=f'{lo}-{hi}', samples=count, all_samples=len(rows),
               sampled_ms=f'{elapsed/NS:.6f}', transfer_ms=f'{copy/NS:.6f}', expert_ms=f'{work/NS:.6f}',
               short_wait=sum(w <= 20_000 for _, _, _, w in parts), ideal_cap_pct=f'{100*bound/elapsed:.4f}',
               break_even_extra_us=f'{gain/count/1000:.3f}', break_even_transfer_pct=f'{100*base/copy:.4f}')
    for p in SLOW:
        out[f'saving_at_{p}_pct'] = f'{(base*100-p*copy)/elapsed:.4f}'
    for limit in (10, 50, None):
        out[f'saving_wait_{limit or "all"}_pct'] = f'{100*(gross(cutoff=limit*1000 if limit else None)-EXTRA*count)/elapsed:.4f}'
    out['saving_lower_pct'] = f'{100*(gross(fraction=33, efficiency=50)-40_000*count)/elapsed:.4f}'
    return out


def report():
    rows = []
    for task, n, turns in (('A1', 852, 4), ('B1', 1368, 5)):
        path = DATA / ('maya-stages-114-'+task.lower()+'-solo.csv')
        events = [(turn, layer, width, [round(x*NS) for x in times])
                  for turn, layer, width, times in samples(path)]
        require(len(events) == n and {r[1] for r in events} == set(range(40))
                and {r[0] for r in events} == set(range(1, turns+1)), 'unexpected event coverage')
        group = [summarize(task, events, *band) for band in BANDS]
        for field in ('samples', 'short_wait'):
            require(group[0][field]+group[1][field] == group[2][field], 'width partition')
        require(group[2]['samples']+group[3]['samples'] == sum(r[2] > 1 for r in events), 'single-row leakage')
        rows.extend(group)
    buf = StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--csv', action='store_true')
    opt = parser.parse_args()
    require(credit(IQ1, 600_000, 900_000, 20_000) == 150_000 and
            credit(IQ1, 600_000, 900_000, 20_001) == 0 and
            credit(IQ2, 900_000, 200_000, 0) == 75_000 and
            credit(IQ2, 0, 200_000, 0) == credit(IQ1, 100, 0, 0) == 0, 'model endpoints')
    data = report()
    if opt.csv:
        sys.stdout.write(data)
    else:
        require(OUT.read_text() == data, 'regenerate maya-overlap192.csv')
        print('PASS  2,220 decode samples, separate tasks and split-transfer scenarios')
