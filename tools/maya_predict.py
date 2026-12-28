"""Look one layer ahead, shadowing LFU32. No copies or routing changes.
Regeneration needs NumPy and route71.bin. Public checks use only the CSV.
"""
import csv
import sys
from pathlib import Path
from collections import Counter

from maya_cache_replay import DATA, IQ1, IQ2, LAYERS, MIXED, read_trace, replay_layer, require

OUT = DATA.with_name('maya-predict.csv')
LINK_GATES = (0.25, 0.5, 0.75)
GATES = (1.0, 1.5, 2.0, 2.5, 3.0)
METHODS = ('frequency32', 'transition', 'combined', 'exact_repeat') + tuple(f'gate{v}' for v in GATES) + ('planner',) + tuple(f'plan{v}' for v in LINK_GATES)
N = 384


class Labels:
    """Collect actual planner selections only on the training prefix."""
    def __init__(self):
        self.rows = []

    def predict(self, step, cache, static, past):
        require(step == len(self.rows), 'training order')

    def score(self, candidates, planned):
        self.rows.append(dict.fromkeys(candidates[:planned], 1))


class Probe:
    def __init__(self, prev, target, total, labels):
        import numpy as np
        cut = len(prev)//2
        self.prev, self.total = prev[cut:], total
        self.lookup = {}
        # Fit only the earlier half. X and Y contain multiplicities per window.
        def matrix(windows):
            m = np.zeros((len(windows), N), dtype=np.float64)
            for i, (_, counts, _) in enumerate(windows):
                for e, count in counts.items():
                    m[i, e] = count
            return m
        x, y = matrix(prev[:cut]), matrix(target[:cut])
        # Include intercept. Ridge regularization keeps rare pairs bounded.
        x = np.column_stack((x, np.ones(cut)))
        ridge = np.eye(N+1)*16
        ridge[-1,-1] = 0
        target_pulls = matrix([(0, c, 0) for c in labels])
        fit = np.linalg.solve(x.T @ x + ridge, x.T)
        coef = fit @ y
        weights = fit @ target_pulls
        self.link = matrix(self.prev) @ weights[:-1] + weights[-1]
        self.pred = matrix(self.prev) @ coef[:-1] + coef[-1]
        for (_, counts, _), (_, picks, _) in zip(prev[:cut], target[:cut], strict=True):
            self.lookup[tuple(counts.items())] = picks

    def predict(self, step, cache, static, past):
        import numpy as np
        width, prev, _ = self.prev[step]
        self.key = tuple(prev.items())
        self.bucket = '1-6' if width <= 6 else '7-16'
        blocked = set(cache) | {static}
        scores = self.pred[step].copy()
        freq = np.array(past, dtype=float)
        combined = scores + freq * (width/128)
        self.guesses = {}
        for name, vec in zip(METHODS[:3], (freq, scores, combined), strict=True):
            vec[list(blocked)] = -np.inf
            self.guesses[name] = int(vec.argmax())
        guess = self.guesses['combined']
        for gate in GATES:
            self.guesses[f'gate{gate}'] = guess if combined[guess] >= gate else None
        link = self.link[step].copy()
        link[list(blocked)] = -np.inf
        pick = int(link.argmax())
        self.guesses['planner'] = pick
        for gate in LINK_GATES:
            self.guesses[f'plan{gate}'] = pick if link[pick] >= gate else None
        match = self.lookup.get(self.key, {})
        self.guesses['exact_repeat'] = max((i for i in match if i not in blocked),
                                           key=match.get, default=None)

    def score(self, candidates, planned):
        for name, guess in self.guesses.items():
            c = self.total[self.bucket, name]
            c['windows'] += 1
            c['planned'] += planned
            if guess is not None:
                c['issued'] += 1
                c['used'] += int(guess in candidates)
                c['on_plan'] += int(guess in candidates[:planned])
        # Update exact matches only after the actual route is available.
        self.lookup[self.key] = {e: len(candidates)-i for i,e in enumerate(candidates)}


def run(path):
    headers, windows, _ = read_trace(path.read_bytes())
    totals = {(b,m):Counter() for b in ('1-6','7-16') for m in METHODS}
    for i in range(1, LAYERS):
        labels = Labels()
        replay_layer(headers[i], windows[i][:len(windows[i])//2], IQ2 if i in MIXED else IQ1,
                     'lfu', 32, True, probe=labels)
        probe = Probe(windows[i-1], windows[i], totals, labels.rows)
        replay_layer(headers[i], windows[i][len(windows[i])//2:], IQ2 if i in MIXED else IQ1,
                     'lfu', 32, True, probe=probe)
    return [dict(width=b, method=m, **{k:c[k] for k in ('windows','planned','issued','used','on_plan')})
            for (b,m),c in totals.items()]


def check(rows):
    for b in ('1-6','7-16'):
        group = [r for r in rows if r['width']==b]
        require([r['method'] for r in group] == list(METHODS), 'methods')
        require(len({(r['windows'],r['planned']) for r in group}) == 1, 'baseline')
        for r in group:
            w,p,n,u,h = (int(r[k]) for k in ('windows','planned','issued','used','on_plan'))
            require(0 <= h <= u <= n <= w and h <= p, 'counts')
            require(n == w or r['method'] not in METHODS[:3], 'coverage')
    require(len(rows)==2*len(METHODS) and sum(int(r['windows']) for r in rows[::len(METHODS)])==1815*39, 'windows')


if __name__ == '__main__':
    if len(sys.argv)>1:
        rows = run(Path(sys.argv[1]))
    else:
        with OUT.open() as f:
            rows = list(csv.DictReader(f))
    check(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
