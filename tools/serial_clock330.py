"""Read numeric engine marks without substituting client delivery timestamps."""
import csv
import re
from statistics import median

from maya_power import matched
from maya_resume import DATA, measure, requests
from maya_rounds142 import KEYS, MARKER, parse, require

TRACE = 'maya ds4 serve: trace '
TIMES = re.compile(' '.join(k + r'=(\d+\.\d)' for k in
                           ('got', 'parsed', 'read_start', 'read_end', 'first_t', 'end')))
COUNTERS = ('generated', 'draft', 'acc', 'rounds')
# DS4_TURN_TRACE rounds both boundaries to tenths of a millisecond.
ERROR_S = 0.000100


def maya_spans(path):
    """Match one DS4_TURN_TRACE line to the following serial rounds142 line."""
    pending = None
    with path.open(encoding='utf-8', errors='replace') as source:
        for line in source:
            if line.startswith(TRACE):
                match = TIMES.fullmatch(line[len(TRACE):].rstrip('\n'))
                require(pending is None and match, 'missing counter or invalid engine trace')
                pending = [100*int(v.replace('.', '')) for v in match.groups()]
                require(pending == sorted(pending), 'engine mark order')
            elif line.startswith(MARKER):
                require(pending is not None, 'engine counter without trace')
                record = parse(line.rstrip('\n'))
                got, _, _, read_end, first, end = pending
                require(abs(end-read_end-round(record['decode_ms']*1000)) <= 101,
                        'engine span and round duration disagree')
                yield dict(got_us=got, first_us=first, end_us=end, generated=record['generated'],
                           draft=record['offered'], acc=record['kept'], rounds=record['calls'])
                pending = None
    require(pending is None, 'trace without engine counter')


def engine_times(path, data, power):
    """Join all spans in order and retain the gaps within continued requests."""
    rows = data['requests']
    if 'engine_spans' in rows[0]:
        source = None
    else:
        require(data['workload'] in ('A1', 'B1'), 'supply Qwen4 engine_spans')
        source = maya_spans(path.with_name(path.stem+'-engine.log'))
    previous = 0
    timed = []
    layouts = []
    for row, (idx, wait, elapsed, _, _, tokens) in zip(rows, power, strict=True):
        if source is None:
            spans = row['engine_spans']
            require(type(spans) is list and spans, 'missing engine spans')
            source_for_row = iter(spans)
        else:
            source_for_row = source
        layout = []
        generated = 0
        while generated < row['out']:
            span = next(source_for_row, None)
            require(type(span) is dict, 'incomplete engine log')
            for key in ('got_us', 'first_us', 'end_us', *COUNTERS):
                require(type(span[key]) is int and span[key] >= 0, 'invalid engine mark or counter')
            got, first, end = (span[k] for k in ('got_us', 'first_us', 'end_us'))
            require(previous <= got < first <= end, 'overlapping or reversed engine span')
            previous = end
            if not layout:
                start, emitted = got, first
            n, d, a, r = (span[k] for k in COUNTERS)
            require(n > 0 and a <= min(d, n-1) and r <= n-1 and
                    (n == 1 or (r > 0 and end > first)), 'inconsistent span counts')
            generated += n
            layout.append((n, d, a, r))
        if source is None:
            require(len(spans) == len(layout), 'extra engine span')
        require(tuple(map(sum, zip(*layout))) == (row['out'], row['draft'], row['acc'], row['rounds']),
                'engine and request counters disagree')
        ttft, seconds = (emitted-start)/1e6, (end-emitted)/1e6
        if idx == 1:
            origin = start
        require((end-origin)/1e6 <= data['task_s']+ERROR_S+0.000010, 'engine exceeds task time')
        # Compare durations only. Wait for the first client payload can include
        # many tokens. The full request must still contain the engine work.
        require(ttft <= wait+ERROR_S+0.000010 and ttft+seconds <= wait+elapsed+ERROR_S+0.000010,
                'engine outside client request')
        require(tokens+1 < 32 or seconds > ERROR_S, 'insufficient engine resolution')
        timed.append((idx, ttft, seconds, tokens))
        layouts.append(tuple(layout))
    require(source is None or next(source, None) is None, 'extra engine record')
    return timed, layouts


def engine_metrics(times):
    long = [(seconds, n) for _, _, seconds, n in times if n+1 >= 32]
    rates = [n/seconds for seconds, n in long]
    return dict(engine_tps=sum(n for _, n in long)/sum(s for s, _ in long),
                median_engine_tps=median(rates), engine_at20=sum(v >= 20 for v in rates),
                engine_at30=sum(v >= 30 for v in rates), first_engine_s=times[0][1],
                median_engine_s=median(t[1] for t in times))


def historical():
    """Keep the original per-span convention when checking the 2026 records."""
    ledger = requests(DATA/'maya-resume.csv')
    with (DATA/'maya-task327.csv').open() as f:
        client = list(csv.DictReader(f))
    with (DATA/'maya-rounds142.csv').open() as f:
        engine = [r for r in csv.DictReader(f) if r['turn'] == '0']
    for key, a, b in zip(KEYS, engine, client, strict=True):
        run, task, arm = key
        require(all(tuple(r[k] for k in ('run','task','arm')) == key for r in (a,b))
                and a['quality'] == b['quality'], 'mixed historical sessions')
        _, _, _, power = matched(DATA/f'maya-power-{run}-{task.lower()}-{arm}.csv')
        rows = []
        for r, (idx, _, seconds, _, _, tokens) in zip(ledger[key], power, strict=True):
            n, rate = measure(r)
            require(idx == r['request'] and n == tokens+1, 'historical request mapping')
            if n >= 32:
                rows.append((idx, rate, tokens/seconds))
        require(len(rows) == int(a['timed']) == int(b['timed']), 'historical coverage')
        summary = dict(run=run, task=task, arm=arm, quality=a['quality'], timed=len(rows))
        for target in (20, 30):
            x = {i for i, v, _ in rows if v >= target}
            y = {i for i, _, v in rows if v >= target}
            require(len(x) == int(a[f'requests_at{target}']) and len(y) == int(b[f'at{target}']),
                    'historical threshold disagreement with published counts')
            summary[f'engine_at{target}'] = len(x)
            summary[f'client_at{target}'] = len(y)
            summary[f'both_at{target}'] = len(x & y)
            summary[f'only_client_at{target}'] = sorted(y-x)
            summary[f'only_engine_at{target}'] = sorted(x-y)
        yield summary


if __name__ == '__main__':
    import json
    print(json.dumps(list(historical()), indent=2))
