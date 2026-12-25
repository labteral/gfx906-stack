"""Check Maya DS4 counters and attribute decode time to individual requests."""
import argparse
import csv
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
