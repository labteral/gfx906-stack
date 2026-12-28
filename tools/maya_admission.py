"""Replay rank131 with selective landings. Private input, public layer totals."""
import csv
import sys
from pathlib import Path

from maya_cache_replay import IQ1, IQ2, MIXED, LAYERS, read_trace, replay_layer, require
from maya_retention import CUT, OUT as BASE, features, forecast

OUT = BASE.with_name('maya-admission.csv')
CASES = [(512, m) for m in (None, 1024, 512, 0, -512)] + [(w, None) for w in (0, 128, 256, 1024)]


def replay(path):
    headers, windows, _ = read_trace(path.read_bytes())
    for i, initial in enumerate(headers):
        x = features(windows[i])
        score = forecast(x, x, fixed=True)
        group = windows[i][CUT:]
        for weight, margin in CASES:
            def rank(t, e, freq, last=None):
                return weight * freq + score[t, e]
            h, p, a = replay_layer(initial, group, IQ2 if i in MIXED else IQ1,
                                   'lfu', 32, True, retention=rank, promote=rank, margin=margin)
            yield dict(layer=i, weight=weight, margin='always' if margin is None else str(margin),
                       slots=len(initial)-1, rows=sum(w for w, _, _ in group),
                       host=h, pulls=p, admissions=a)


def check(data):
    # A full one-slot cache should bypass expert 2 and admit 3 in the same
    # window. The final hit proves both pulls were paid and the victim reused.
    windows = [(1, {1:1, 8:1}, 0), (1, dict.fromkeys(range(2, 8), 1), 0),
               (1, {3:1}, 0)]
    def score(t, e, f, last):
        return {1:10, 2:1, 3:12}.get(e, 0)
    args = ([0, 1], windows, IQ1, 'lfu', 32, True)
    require(replay_layer(*args, retention=score, margin=0) == (8, 3, 2), 'bypass')
    require(replay_layer(*args, retention=score) == (9, 3, 2), 'unconditional landing')
    require(replay_layer(*args, retention=score, margin=9) == (9, 3, 2), 'tie')
    with BASE.open() as f:
        ref = [r for r in csv.DictReader(f) if r['method'] == 'fixed_order']
    require(len(ref) == LAYERS and len(data) == LAYERS*len(CASES), 'geometry')
    for j, r in enumerate(data):
        i, m = divmod(j, len(CASES))
        weight, margin = CASES[m]
        require(int(r['weight']) == weight, 'weight')
        require(r['margin'] == ('always' if margin is None else str(margin)), 'margin')
        keys = ['layer','slots','rows']
        if not m:
            keys.extend(['host','pulls','admissions'])
        require(all(int(r[k]) == int(ref[i][k]) for k in keys), 'rank131 mismatch')
        require(0 <= int(r['admissions']) <= int(r['pulls']) <= int(r['host']) <= 6*int(r['rows']), 'counts')
    for m in range(len(CASES)):
        group = data[m::len(CASES)]
        def traffic(key):
            return sum(int(r[key])*(IQ2 if int(r['layer']) in MIXED else IQ1)
                       for r in group)/int(group[0]['rows'])/1e6
        print(group[0]['weight'], group[0]['margin'], round(traffic('host'),3), round(traffic('pulls'),3),
              sum(int(r['admissions']) for r in group), file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        data = list(replay(Path(sys.argv[1])))
    else:
        with OUT.open() as f:
            data = list(csv.DictReader(f))
    check(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
