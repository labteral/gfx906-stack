#!/usr/bin/env python3
"""Check LDS lifetimes and the compiled IQ4_XS gate/up barrier change without a GPU."""
import argparse
import csv
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-barrier274.patch'
TABLE = ROOT / 'docs/data/qwen4-barrier274.csv'
TRIAL = '76b79b85da8d7cc34037b1db67f19b4503014638'
FLAG = 'STRATA_TEST_BARRIER274'
GUARD = iq.GUARD.replace(iq.FLAG+' == 1', f'({FLAG} == 1 || {FLAG} == 2)')
NT, WIDTH = 256, 4


def replay(entries, before=False, *, staged=True, reduced=True, alias=False, sub16=False):
    """Check all overlapping lifetimes, allowing arbitrary skew between the four waves.

    Epochs advance only at whole-block barriers. Every shared word has one writer,
    and even the last possible reader must finish before the next write.
    """
    epoch = consumed = 0
    written, read = {}, {}
    words = (2560 if sub16 else 2048) // 32 * 9
    start = 0 if alias else WIDTH * 64  # fixed result array followed by dynamic LDS

    def store(addr):
        require(read.get(addr, -1) < epoch, 'overwrite before last read')
        require(written.get(addr, (-1,))[0] < epoch, 'two writers in one epoch')
        written[addr] = epoch, chunk

    def load(addr):
        require(addr in written and written[addr][1] == chunk, 'missing or stale word')
        require(written[addr][0] < epoch, 'unpublished word')
        read[addr] = epoch

    for chunk in range(0, entries, WIDTH):
        n = min(WIDTH, entries-chunk)
        epoch += before
        for j in range(n):
            for tid in range(NT):
                for i in range(tid, words, NT):
                    store(start + j*words + i)
        epoch += staged
        # Conservatively treat every copied word as needed by all waves.
        for i in range(n*words):
            load(start+i)
        # 64 result words per live entry. One producer per logical group of lanes.
        for tid in range(0, NT, 16 if sub16 else 32):
            for p in range(2 if sub16 else 4):
                first = 16*p + tid//(16 if sub16 else 32)
                for j in range(n):
                    store(64*j + first)
                    store(64*j + first + (32 if sub16 else 8))
        epoch += reduced
        for tid in range(32*n):
            row, lane = divmod(tid, 32)
            load(64*row + lane)
            load(64*row + 32 + lane)
            consumed += 2
    require(consumed == entries*64, 'incomplete results')
    return epoch


def check_schedule():
    for sub16 in (False, True):
        for entries in range(18):
            chunks = (entries+WIDTH-1)//WIDTH
            for before in (False, True):
                require(replay(entries, before, sub16=sub16) == (2+before)*chunks, 'barrier count')
        for change in (dict(staged=False), dict(reduced=False), dict(alias=True)):
            try:
                replay(9, sub16=sub16, **change)
            except ValueError as exc:
                require(str(exc) == ('overwrite before last read' if 'alias' in change else 'unpublished word'),
                        'unexpected rejection')
            else:
                raise ValueError('unsafe schedule accepted')
    print('PASS  72 schedules, 6 unsafe variants rejected')


def restore(work, repo, env):
    base, trial, apply = iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD, occurrences=1)
    body = between(base, ' native_gu_fused_kernel(', '\n}\n')
    require('constexpr int LDS_NT = 4;' in base and body.count('__syncthreads();') == 3, 'barrier layout')
    guard = between(trial, GUARD, '#endif') + '#endif\n    '
    require('if constexpr (TG == 23 && NT == 256 && !SKIP_HOT && !NV64_SUB16 && !SUB16_64)' in guard
            and 'if constexpr (STRATA_TEST_BARRIER274 == 1) __builtin_amdgcn_s_waitcnt(0x70);' in guard
            and trial.replace(guard, '') == base, 'guard scope')
    pos = trial.index(GUARD)
    require(pos == base.index(body) + body.index('        __syncthreads();'), 'wrong barrier removed')
    return apply


def instructions(text, mode, *, relaxed):
    """Preserve every encoded operand and resolve every branch across the edit."""
    pattern = r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ((?:[0-9A-F]{8}\b ?)+)'
    code = [(op, int(loc, 16), words.split()) for op, loc, words in re.findall(pattern, text, re.M)]
    # Mode 1 removes the barrier alone. In mode 2 LLVM also moves a wait
    # into the copy loop and widens the wait at the publication barrier.
    full, local = ('s_waitcnt', ['BF8C0070']), ('s_waitcnt', ['BF8CC07F'])
    delta = {108: ('s_barrier', ['BF8A0000'])} if mode == 0 else {}
    if relaxed:
        delta.update({118: local, 151: full} if mode == 2 else {107: full, 152: local})
    for i, value in delta.items():
        require(code[i][::2] == value, 'synchronization sequence')
    kept = [row for i, row in enumerate(code) if i not in delta]
    start = {pc: n for n, (_, pc, _) in enumerate(kept)}
    result = []
    for op, pc, words in kept:
        if op == 's_branch' or op.startswith('s_cbranch_'):
            offset = int(words[0][4:], 16)
            dest = pc+4+4*(offset-65536 if offset >= 32768 else offset)
            require(len(words) == 1 and dest in start, 'branch to edited instruction')
            result.append((op, words[0][:4], start[dest]))
        else:
            result.append((op, words))
    require(len(result) == 4293-2*relaxed, 'incomplete disassembly')
    return result


def compare(tool, first, pinned, free):
    def asm(co):
        return tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + iq.TARGET, co)

    rows = []
    base = asm(first)
    for mode, co, label in ((1, pinned, 'barrier274'), (2, free, 'free274')):
        pair = iq.compare(tool, first, co, label=label, offsets=(0, 0))
        require(instructions(base, 0, relaxed=mode == 2) == instructions(asm(co), mode, relaxed=mode == 2),
                'changed body or branch')
        rows.extend(pair[mode-1:])
    return rows


def table():
    iq.validate(iq.TABLE.read_text())
    base = next(csv.DictReader(iq.TABLE.read_text().splitlines()))
    trial = dict(base, arm='barrier274', code_bytes='26920', instructions='4293', barriers='2',
                 sha256='edaea4364175dd1d7903e91156ffdf0faeaa7ee5623984a251a4a93bd13d0c23')
    moved = dict(trial, arm='free274', sha256='6d5894db62865fb522b468eae820c425fe8dbf5adcd547105f35af2a00f0999a')
    rows = list(csv.DictReader(TABLE.read_text().splitlines()))
    require(rows == [base, trial, moved], 'barrier274 table')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    args = parser.parse_args()
    published = table()
    check_schedule()
    if not args.strata:
        require(not args.inputs, 'supply --strata to compile')
        return
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp / 'repo'
        work.mkdir()
        cc = Path(shutil.which(args.clang) or args.clang).resolve()
        env = iq.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        apply = restore(work, args.strata.resolve(), env)
        print('PASS  pinned 0067, first barrier only, exact reversal', flush=True)
        if args.inputs:
            builds = iq.compile_images(tmp, work, env, cc, args.inputs.resolve(), apply, FLAG,
                                       ('barrier274', 'free274'))
            rows = compare(*builds)
            require([{k: str(v) for k, v in r.items()} for r in rows] == published, 'compiled table differs')
            print('PASS  gfx906 gate and up, identical arithmetic and branch targets')


if __name__ == '__main__':
    main()
