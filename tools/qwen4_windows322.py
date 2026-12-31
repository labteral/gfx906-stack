#!/usr/bin/env python3
"""Compare three private q4_lite CLI runs across the first non-identity QSA selection."""
import argparse
from pathlib import Path
import re
import sys

from qwen4_offline import require

# Native pack, ordinary causal positions, --spec 4, forced width four after the first row.
PROMPT = 2048
FIRST_SELECTION = 2048 + 4  # idx_top_k + idx_block cells
WINDOW = re.compile(rb'([0-9]+) ([0-9]+) ([14]) [0-9a-f]{16}((?: [0-9]{1,10}){1,4})\n')
SPEC = re.compile(rb'speculation +([0-9]+) rounds of 4, drafts accepted ([0-9]+) of ([0-9]+) \(([01]\.[0-9]{3})\), ([1-4]\.[0-9]{2}) tokens per round')
FOLLOW = re.compile(rb'follow +([0-9]+) of ([0-9]+) emitted tokens differ from the argmax')


def ids(data):
    require(re.fullmatch(rb'[0-9,\s]+', data), 'invalid token list')
    tokens = tuple(map(int, data.replace(b',', b' ').split()))
    require(all(t < 2**31 for t in tokens), 'invalid token id')
    return tokens


def footer(profile, key, pattern):
    lines = [line for line in profile.splitlines() if line.split()[:1] == [key]]
    require(len(lines) == 1, 'missing or repeated summary')
    match = pattern.fullmatch(lines[0])
    require(match, 'unexpected summary format')
    return match.groups()


def check(trace, profile, follow):
    *totals, fraction, rate = footer(profile, b'speculation', SPEC)
    rounds, accepted, offered = map(int, totals)
    different, emitted = map(int, footer(profile, b'follow', FOLLOW))
    require(emitted == len(follow) and emitted >= FIRST_SELECTION - PROMPT + 2, 'incomplete continuation')
    rows = trace.splitlines(keepends=True)
    require(rounds == len(rows) and offered == (rounds - 1) * 3 and accepted <= offered, 'wrong window totals')
    require(rounds >= 3 and fraction == f'{accepted/offered:.3f}'.encode()
            and rate == f'{(rounds+accepted)/rounds:.2f}'.encode(), 'inconsistent draft summary')
    pos = PROMPT - 1
    mismatches = 0
    predictions = []
    for i, row in enumerate(rows):
        m = WINDOW.fullmatch(row)
        require(m and int(m[1]) == i and int(m[3]) == (1 if i == 0 else 4), 'bad index, width or record')
        start = int(m[2])
        if i:
            # Only the committed prefix of a speculative window enters the continuation.
            n = start - pos
            require(1 <= n <= len(predictions), 'invalid window advance')
            offset = pos - (PROMPT - 1)
            require(offset + n < emitted, 'extra window after completion')
            mismatches += sum(x != y for x, y in zip(predictions[:n], follow[offset:offset + n], strict=True))
        else:
            require(start == pos, 'expected a native 2048-token prompt')
        predictions = ids(m[4])
        require(len(predictions) == int(m[3]), 'wrong argmax count')
        pos = start
    # The final commit can extend past --max-new. Only emitted rows contribute to follow.
    offset = pos - (PROMPT - 1)
    final = rounds + accepted - offset
    require(1 <= emitted - offset <= final <= len(predictions), 'invalid final commit')
    mismatches += sum(x != y for x, y in zip(predictions[:emitted - offset], follow[offset:], strict=True))
    require(mismatches == different, 'wrong pre-substitution argmax count')
    return rounds, accepted, offered, different


def compare(paths, follow):
    files = [path / name for path in paths for name in ('windows', 'profile', 'status')]
    require(len(paths) == 3 and len({(s.st_dev, s.st_ino) for s in map(Path.stat, files)}) == 9,
            'need three independent runs')
    results = []
    for path in paths:
        require((path / 'status').read_bytes() == b'0\n', 'unsuccessful run')
        trace = (path / 'windows').read_bytes()
        results.append((trace, check(trace, (path / 'profile').read_bytes(), follow)))
    require(results[0] == results[2], 'controls disagree')
    require(results[0] == results[1], 'trial differs from controls')
    return results[0][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--follow', type=Path, required=True, help='same complete --spec-follow token list')
    parser.add_argument('paths', nargs=3, type=Path, metavar='DIR', help='control, trial, control')
    args = parser.parse_args()
    rounds, accepted, offered, different = compare(args.paths, ids(args.follow.read_bytes()))
    print(f'PASS  three matching runs, {rounds} windows each, {accepted}/{offered} drafts accepted, '
          f'{different} emitted tokens differ from the unforced argmax')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'FAIL  {exc}')
