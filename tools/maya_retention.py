"""Compare eviction and transfer tie rankings on a frozen routing trace.

Regeneration requires NumPy and route71.bin. Public checks use only aggregate
counts. No candidate can add a speculative pull, evict a hit, or change the
number of slots. Different victims can change subsequent misses and pulls.
"""
import csv
import sys
from pathlib import Path

from maya_cache_replay import DATA, IQ1, IQ2, LAYERS, MIXED, read_trace, replay_layer, require

OUT = DATA.with_name('maya-retention.csv')
METHODS = ('lfu32', 'age', 'local', 'adjacent', 'blend', 'tie', 'prior', 'rolling', 'prior_blend',
           'blend_order', 'rolling_order', 'prior_order', 'decay_order', 'fixed_order')
CUT = 1815


def features(windows):
    import numpy as np
    x = np.zeros((len(windows), 384))
    for j, (_, counts, _) in enumerate(windows):
        x[j, list(counts)] = 1
    return x


def forecast(x, target, fixed=False, output=None):
    """Fit on past windows only. Predict presence in the next four visits."""
    import numpy as np
    n = CUT - 4
    y = sum(target[k:k+n] for k in range(1, 5))
    train = x[:n]
    center = train.mean(axis=0)
    z = train - center
    mean = y.mean(axis=0)
    w = np.linalg.solve(z.T @ z + 128*np.eye(z.shape[1]), z.T @ (y - mean))
    if fixed:
        coefficients = np.rint(np.vstack((mean-center @ w, w))*4096)
        require(abs(coefficients).max() < 32768, 'fixed point overflow')
        if output is not None:
            output.write(coefficients.astype('<i2').tobytes())
        return x[CUT:] @ coefficients[1:] + coefficients[0]
    return (x[CUT:] - center) @ w + mean


def run(path, output=None):
    headers, windows, _ = read_trace(path.read_bytes())
    prev = None
    for i, initial in enumerate(headers):
        group = windows[i][CUT:]
        rows = sum(w for w, _, _ in group)
        blob = IQ2 if i in MIXED else IQ1
        x = features(windows[i])
        prior = x[:CUT].mean(axis=0)
        # Rolling counts strictly before the current window. Reset at CUT.
        rolling = x[CUT:].cumsum(axis=0)
        rolling[256:] = rolling[256:] - rolling[:-256]
        def long_score(t, e, f, last):
            return f + (rolling[t-1, e]/8 if t else 0)
        # Online fixed-point exponential average. Read before incorporating this visit.
        decay = rolling.astype('int32')
        decay[0] = 0
        for t in range(1,len(group)):
            state = decay[t-1]
            decay[t] = state - ((state+64) >> 7) + 512*x[CUT+t-1]
        local = forecast(x, x)
        fixed = forecast(x, x, fixed=True, output=output)
        # Layer zero has no preceding layer. Use the local model there.
        adj = forecast(prev, x) if i else local
        prev = x
        strategies = {
            'lfu32': None,
            'age': lambda t,e,f,last: f - (t-last)/8,
            'local': lambda t,e,f,last: local[t,e],
            'adjacent': lambda t,e,f,last: adj[t,e],
            'blend': lambda t,e,f,last: f/8 + (adj[t,e] + local[t,e])/2,
            'tie': lambda t,e,f,last: (f, adj[t,e]),
            'fixed': lambda t,e,f,last: 512*f + fixed[t,e],
            'decay': lambda t,e,f,last: 2048*f + int(decay[t,e]),
            'prior': lambda t,e,f,last: prior[e],
            'rolling': long_score,
            'prior_blend': lambda t,e,f,last: f + 32*prior[e],
        }
        for method in METHODS:
            promote = None
            if method.endswith('_order'):
                key = method[:-6]
                rank = strategies['prior_blend' if key == 'prior' else key]
                promote = lambda t, e, f: rank(t, e, f, t)
            else:
                rank = strategies[method]
            h, p, a = replay_layer(initial, group, blob, 'lfu', 32, True,
                                   retention=rank, promote=promote)
            yield dict(layer=i, method=method, slots=len(initial)-1, rows=rows,
                       host=h, pulls=p, admissions=a)


def check(data):
    with DATA.with_name('maya-layer-budget.csv').open() as f:
        baseline = list(csv.DictReader(f))
    require(len(baseline) == LAYERS and len(data) == LAYERS*len(METHODS), 'geometry')
    require(sum(int(b['slots']) for b in baseline) == 767, 'capacity')
    for j, r in enumerate(data):
        i, m = divmod(j, len(METHODS))
        ref = baseline[i]
        require(int(r['layer']) == i == int(ref['layer']) and r['method'] == METHODS[m], 'ordering')
        require(int(r['slots']) == int(ref['slots']) and int(r['rows']) == int(ref['test_rows']), 'budget')
        h, p, a = (int(r[k]) for k in ('host','pulls','admissions'))
        require(0 <= a <= p <= h <= 6*int(r['rows']), 'counts')
        if not m:
            require((h,p) == (int(ref['test_base_host']),int(ref['test_base_pulls'])), 'baseline mismatch')


def summary(data):
    check(data)
    for m in METHODS:
        group = [r for r in data if r['method']==m]
        def traffic(key):
            return sum(int(r[key])*(IQ2 if int(r['layer']) in MIXED else IQ1)
                       for r in group)/int(group[0]['rows'])/1e6
        yield m, traffic('host'), traffic('pulls')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        # Private little-endian table, one intercept and 384 feature rows per layer.
        with Path(sys.argv[2]).open('xb') as output:
            data = list(run(Path(sys.argv[1]), output))
    elif len(sys.argv)>1:
        data = list(run(Path(sys.argv[1])))
    else:
        with OUT.open() as f:
            data = list(csv.DictReader(f))
    for m,h,p in summary(data):
        print(f'{m:10} host {h:.3f} PCIe {p:.3f} MB/row', file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
