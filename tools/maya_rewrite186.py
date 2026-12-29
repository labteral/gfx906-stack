#!/usr/bin/env python3
"""Replay the opt-in Maya lookup patch, with no source offset. Default checks the published table.

With --maya only, compile and exercise the real Lookup on synthetic tokens.
Add --tokenizer for the public edits and --session for the local B1 file.
--log checks numeric counters only, never prompts or replies.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_rewrite185 as replay
from maya_cache_replay import require

base = replay.base
REPORT = base.DATA / 'maya-rewrite186.csv'
PUBLIC = replay.GROUPS + ('fenced', 'fenced-twice', 'json-out', 'json-both')
PRIVATE = ('B1-file', 'B1-fenced', 'B1-json-out', 'B1-json-both')
AUDIT = 'ds4: rewrite186 '
FIELDS = ('on', 'aligned', 'learned', 'changed', 'used', 'hit', 'miss')


def frames(encode, text, edited, twice):
    # Synthetic surroundings only. Tokenize across the file boundaries.
    fence = chr(96)*3
    label = '' if twice is not None else 'B1-'
    prompt = 'User\nPlease apply the edit below.\nFile\n'+fence+'python\n'+text+'\n'+fence
    tail = '\nKeep all other lines unchanged.\nAssistant\n'
    prefix = 'Here is the revised file.\n'+fence+'python\n'
    def payload(content):
        return json.dumps({'content': content}, ensure_ascii=False, separators=(',', ':'))
    def case(name, left, right):
        ids = encode(left+tail)
        return label+name, ids, len(ids), encode(right)
    yield case('fenced', prompt, prefix+edited+'\n'+fence+'\n')
    if twice is not None:
        yield case('fenced-twice', prompt, prefix+twice+'\n'+fence+'\n')
    yield case('json-out', prompt, payload(edited))
    yield case('json-both', 'User\nPlease apply the edit below.\nFile\n'+payload(text), payload(edited))


def published(private=True):
    return [{k: v if k in ('group', 'mode') else int(v) for k,v in row.items()}
            for row in base.read(REPORT) if private or row['group'] not in PRIVATE]


def check(rows, private=True):
    cells = replay.check(rows, private, PUBLIC + (PRIVATE if private else ()))
    for key, ref in replay.check(replay.published(private), private).items():
        if key[2:] == ('anchor', 0):
            require(cells[key] == ref, 'control differs from the original index')
    return cells


def audit(lines, control=False):
    totals = dict.fromkeys(FIELDS[1:], 0)
    count = 0
    for line in lines:
        if AUDIT not in line:
            continue
        row = re.fullmatch(' '.join(k+r'=(\d+)' for k in FIELDS), line.split(AUDIT, 1)[1].strip())
        require(row, 'malformed audit')
        on, aligned, learned, changed, used, hit, miss = nums = list(map(int, row.groups()))
        require(on == int(not control) and max(nums) < 2**32, 'wrong arm or counter overflow')
        require(hit+miss <= used <= changed and (learned or not changed) and
                (aligned or not learned) and (on or not any(nums[1:])), 'inconsistent audit')
        count += 1
        for key, val in zip(totals, nums[1:], strict=True):
            totals[key] += val
    require(count, 'missing audit')
    return dict(requests=count, **totals)


def test_audit():
    line = AUDIT+'on=1 aligned=2 learned=1 changed=4 used=3 hit=1 miss=1'
    off = AUDIT+'on=0 aligned=0 learned=0 changed=0 used=0 hit=0 miss=0'
    require(audit([line, line])['used'] == 6 and audit([off], True)['changed'] == 0, 'counts')
    for bad in ('', line+' tail', line.replace('miss=1', 'miss=3'), off,
                line.replace('aligned=2', 'aligned=0'), line.replace('learned=1', 'learned=0')):
        try:
            audit([bad])
        except ValueError:
            continue
        raise ValueError('bad audit accepted')


def run(args, work):
    replay.build(args.maya, work, args.sanitize, pilot=True)
    env = dict(os.environ, DS4_TEST_ANCHOR135='1', DS4_TEST_REWRITE186='1')
    if not args.tokenizer:
        for anchor in ('0', '1'):
            for on in ('0', '1', '10'):
                sp.run(['./replay', '--test'], cwd=work, check=True,
                       env=dict(env, DS4_TEST_ANCHOR135=anchor, DS4_TEST_REWRITE186=on))
        print('PASS  Maya automatic edit guards and synthetic lookup')
        return
    cases = list(replay.corpus(args.maya, work, args.tokenizer, args.session, frames))
    # No boundary metadata in the test: both length fields are the entire prompt.
    raw = ''.join(' '.join(map(str, (len(a), len(a), len(b), *a, *b)))+'\n' for _, a, _, b in cases)
    output = sp.check_output(['./replay'], cwd=work, input=raw, text=True, env=env)
    rows = replay.aggregate(cases, output, PUBLIC + (PRIVATE if args.session else ()))
    check(rows, bool(args.session))
    if args.csv:
        base.emit(rows)
    else:
        require(rows == published(bool(args.session)), 'different replay')
        print('PASS  Maya automatic edit replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--session', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--csv', action='store_true')
    parser.add_argument('--log', type=Path)
    parser.add_argument('--control', action='store_true')
    args = parser.parse_args()
    require(args.maya or not (args.sanitize or args.tokenizer), 'missing --maya')
    require(args.tokenizer or not (args.session or args.csv), 'missing --tokenizer')
    require(not (args.log and args.maya) and (args.log or not args.control), 'invalid log mode')
    test_audit()
    if args.log:
        with args.log.open(errors='replace') as f:
            print(json.dumps(audit(f, args.control)))
    elif args.maya:
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0')
        with tempfile.TemporaryDirectory() as tmp:
            os.environ.update(TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+'/modules')
            run(args, Path(tmp))
    else:
        check(published())
        print('PASS  Maya automatic edit counts, controls and audit')


if __name__ == '__main__':
    main()
