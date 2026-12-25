"""Check Maya DS4 counters and attribute decode time to individual requests."""
import argparse
import csv
import math
import re
from pathlib import Path


def extract(text, requests):
    # Earlier attempts and server warmups precede the measured session.
    blocks = re.split(r'maya ds4 serve: prompt (?=\d+ tokens =)', text)[1:]
    if not requests or len(blocks) < len(requests):
        raise ValueError('incomplete session')
    for row, block in zip(requests, blocks[-len(requests):]):
        def numbers(pattern):
            match, = re.findall(pattern, block)
            return map(int, match)

        prompt, reused, output, ms = numbers(
            r'^(\d+) tokens = (\d+) reused .*?, (\d+) generated in (\d+) ms')
        kept, offered, ds_kept, ds_offered = numbers(
            r'drafts (\d+) of (\d+) kept \(DSpark (\d+) of (\d+)\)')
        verified, = map(int, re.findall(r'serve decode: (\d+) tokens', block))
        fields = ('prompt', 'reused', 'output', 'accepted', 'drafted')
        if tuple(int(row[k]) for k in fields) != (prompt, reused, output, kept, offered):
            raise ValueError('mismatched request ' + row['request'])
        if not (0 <= ds_kept <= ds_offered <= offered and 0 <= kept - ds_kept <= offered - ds_offered):
            raise ValueError('invalid draft counters')
        if verified - (offered - kept) not in (output - 1, output):
            raise ValueError('unexplained verification rows')
        yield dict(request=row['request'], decode_ms=ms, verified=verified,
                   ds_kept=ds_kept, ds_offered=ds_offered,
                   lookup_kept=kept - ds_kept, lookup_offered=offered - ds_offered)


def latency(requests, wall):
    """Partition serial client time; the first tool delta also counts as text."""
    if not requests or not math.isfinite(wall) or wall <= 0:
        raise ValueError('invalid session')
    groups = {}
    for i, row in enumerate(requests, 1):
        first, text, total = (float(row[k]) for k in ('ttft_s', 'first_text_s', 'total_s'))
        if int(row['request']) != i or not 0 <= first <= text <= total <= wall:
            raise ValueError('invalid timeline at request %d' % i)
        for key in ('all', 'turn-' + row['user_turn']):
            sec = groups.setdefault(key, [0., 0., 0.])
            sec[0] += first
            sec[1] += text - first
            sec[2] += total - text
    wait, gap, tail = groups['all']
    other = wall - sum(groups['all'])
    if other < 0:
        raise ValueError('wall time shorter than serial requests')
    print('group ttft_s until_text_or_tool_s remaining_s')
    for key, times in groups.items():
        print(key, *(f'{t:.2f}' for t in times))
    print(f'wall_s={wall:.2f} outside_requests_s={other:.2f} target_5x_s={wall/5:.2f}')
    # Counterfactuals, not predictions. Keep all other phases and work fixed.
    for key, saved in [('ttft', wait), ('gap', gap), ('post_first', gap + tail)]:
        limit = wall / (wall - saved) if saved < wall else math.inf
        print(f'zero_{key}_speedup={limit:.3f}x')


def report(requests, counters, target=20):
    if not requests or len(requests) != len(counters):
        raise ValueError('incomplete counters')
    totals = {}
    for row, counts in zip(requests, counters):
        if row['request'] != str(counts['request']):
            raise ValueError('request order mismatch')
        output = int(row['output'])
        if output < 32:
            continue
        seconds = output / float(row['decode_tps'])
        for key in ('all', 'turn-' + row['user_turn']):
            group = totals.setdefault(key, [0, 0., 0, 0, 0])
            group[0] += output
            group[1] += seconds
            group[2] += int(counts['verified'])
            group[3] += int(counts['decode_ms'])
            group[4] += int(counts['ds_offered']) - int(counts['ds_kept'])
    print('group output rate budget_delta_s verified ms_per_row ds_rejected')
    for key, (out, sec, rows, ms, rejected) in totals.items():
        print(f'{key} {out} {out/sec:.3f} {sec-out/target:+.2f} {rows} {ms/rows:.2f} {rejected}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('requests', type=Path)
    p.add_argument('counters', type=Path)
    p.add_argument('--wall', type=float, help='measured serial session seconds, excluding server startup')
    p.add_argument('--extract', type=Path, help='extract counters from an engine log into a NEW file')
    args = p.parse_args()
    with args.requests.open() as f:
        requests = list(csv.DictReader(f))
    if args.extract:
        data = list(extract(args.extract.read_text(), requests))
        with args.counters.open('x') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    else:
        with args.counters.open() as f:
            data = list(csv.DictReader(f))
    report(requests, data)
    if args.wall is not None:
        latency(requests, args.wall)
