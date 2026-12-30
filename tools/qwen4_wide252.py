#!/usr/bin/env python3
"""Replay the Qwen4 wide exchange and scheduling changes together. No GPU execution."""
import argparse
from contextlib import redirect_stdout
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_lds243 as lds
import qwen4_load244 as packed
import qwen4_spill245 as sched
from qwen4_lds243 import TOOLS, W, check, q, run

SWITCH = 'STRATA_TEST_WIDE252'
PATCHES = (
    (lds.PATCH, 'c232a9672d11c78106aa7d6aa641110c2a791548'),
    (packed.PATCH, '30911efcb758ea2ba5e1007c09e502cd2f65d3c8'),
    (sched.PATCH, '2ca0cd24846a09bfeb256563f9a2e9e1cd93ac69'),
    (TOOLS/'qwen4-wide252.patch', 'f0834ade1ddf758045ed0136cca23968c12fa316'),
)
DATA = TOOLS.parent/'docs/data/qwen4-wide252.csv'
FIELDS = (*sched.FIELDS[:-1], 'read_sites', 'write_sites', 'read_bytes_per_lane', 'write_bytes_per_lane',
          'changed_kernels', 'sha256')
SCOPE = (0, 2, 2, 16, 16)


def overlay(work):
    lds.restore_wide(work)
    digests = [q.head.BLOBS[W]] + [oid for _, oid in PATCHES]
    def apply(reverse=False):
        for i in (reversed(range(len(PATCHES))) if reverse else range(len(PATCHES))):
            patch = PATCHES[i][0]
            args = ['git','apply','--no-index']
            stats = run(work, [*args,'--numstat',patch], stage='scope')
            check([Path(l.split('\t')[-1]) for l in stats.decode().splitlines()] == [W], 'wrong patch scope')
            check(q.h.blob(work/W) == digests[i+int(reverse)], 'unexpected input')
            run(work, [*args,'--whitespace=error-all',*(['-R'] if reverse else []),patch], stage=patch.name)
            check(q.h.blob(work/W) == digests[i+int(not reverse)], 'unexpected output')
    apply()
    apply(True)
    apply()
    return apply


def core(text, tag):
    """Select the input, matrix loop and 32 partial sums reaching the first workgroup barrier."""
    body, = [b for b in text.split('define ') if tag in b.partition('\n')[0]]
    lines = body.split('\n}',1)[0].splitlines()
    barrier = '  tail call void @llvm.amdgcn.s.barrier()'
    check(lines.count(barrier) == 2 and lines.count(sched.MARK) == 1, 'barrier count')
    prefix = lines[:lines.index(barrier)]
    label, = [int(x.split('%')[1]) for x in prefix if x.startswith('  br label %')]
    first = next(i for i,l in enumerate(lines) if l.startswith(str(label)+':'))
    last = max(i for i,l in enumerate(lines) if '!llvm.loop ' in l)
    check(first > len(prefix) and first < lines.index(sched.MARK) < last and
          sum(' = phi float ' in l for l in prefix) == 32, 'unexpected accumulator loop')
    return prefix + lines[first:last+1], label


def check_core(a, b, tag):
    left, start = core(a, tag)
    right, other = core(b, tag)
    # The exchange precedes the matrix loop in textual IR. The new blocks
    # shift later SSA numbers by one constant offset. Loop and TBAA metadata
    # also shift after an extra range record. Check their definitions too.
    shift = other - start
    check(shift == 248 and len(left) == len(right), 'unexpected loop extent')
    def renumber(m):
        n = int(m[0])
        return str(n-shift if n >= other else n)
    def metadata(m):
        n = int(m[1])
        return '!' + str(n-1 if n > 20 else n)
    def normalize(s):
        return re.sub(r'!(\d+)', metadata, re.sub(r'(?<=%)\d+|^\d+(?=:)', renumber, s))
    check(left == list(map(normalize, right)), 'matrix computation, address or accumulator changed')
    def definitions(s):
        return dict(re.findall(r'^!(\d+) = (.*)$', s, re.M))
    before, after = definitions(a), definitions(b)
    todo = set(re.findall(r'!(\d+)', '\n'.join(left)))
    seen = set()
    while todo:
        key = todo.pop()
        seen.add(key)
        shifted = str(int(key) + (int(key) >= 20))
        check(before[key] == re.sub(r'!(\d+)', metadata, after[shifted]), 'changed IR metadata')
        todo.update(set(re.findall(r'!(\d+)', before[key])) - seen)


def verify_ir(modules):
    for name, tag in sched.TARGETS.items():
        a, b = modules
        check_core(a, b, tag)
        pos = re.search(r'^define [^\n]*' + tag, b, re.M).start()
        for token, edit in ((' = fmul ', ' = fadd '), ('addrspace(3)', 'addrspace(1)')):
            bad = b[:pos] + b[pos:].replace(token, edit, 1)
            try:
                check_core(a, bad, tag)
            except RuntimeError:
                continue
            raise RuntimeError('missed IR mutation')
        print('PASS ', name, 'matrix loop and 32 partial sums, two IR mutations rejected')


def collect(images):
    base, control = images[0]
    pair = {(k,4) for k in sched.TARGETS}
    expected = {(r['kernel'], int(r['tn']), int(r['mode'])):r for r in lds.table()}
    schedule = {(r['kernel'], int(r['mode'])):r for r in sched.table()}
    for mode,(symbols,rows) in images.items():
        changed = {key for key, row in rows.items() if row != control[key]}
        check(symbols.keys() == base.keys() and rows.keys() == control.keys() and
              sum(r != base[k] for k,r in symbols.items()) == SCOPE[mode] and
              changed == (set(control) if mode >= 3 else pair if mode else set()), 'unexpected scope')
        for (k,t),r in rows.items():
            ref = expected[k,t,lds.selected(k,t) if mode >= 3 else 0]
            if (k,t) in pair and mode:
                # The two wider projections use only the scheduler in 1/3 and
                # combine it with the vector exchange in 2/4.
                ref = schedule[k,1] if mode in (1,3) else images[2][1][k,t]
            check(all(str(r[f]) == str(v) for f,v in ref.items() if f not in ('kernel','mode','tn')),
                  'kernel differs from isolated build')
    return [{f:str(row[f]) for f in FIELDS} for k in sched.TARGETS for mode in range(5)
            for row in [dict(images[mode][1][k,4], kernel=k, mode=mode, changed_kernels=SCOPE[mode])]]


def validate(rows):
    check([(r['kernel'],r['mode']) for r in rows] ==
          [(k,str(m)) for k in sched.TARGETS for m in range(5)], 'missing or duplicated arm')
    prior = {(r['kernel'],r['mode']):r for r in sched.table()}
    for k in sched.TARGETS:
        group = [r for r in rows if r['kernel'] == k]
        base, scheduling, both = group[:3]
        for m,row in enumerate(group):
            check(tuple(row) == FIELDS and row['changed_kernels'] == str(SCOPE[m]), 'record shape')
            if m < 2:
                check(all(row[f] == v for f,v in prior[k,str(m)].items()), 'isolated schedule drift')
            if m >= 3:
                check(all(row[f] == group[m-2][f] for f in FIELDS if f not in ('mode','changed_kernels')),
                      'combined kernel drift')
            check(all(row[f] == base[f] for f in ('dots','global_stores','global_loads','group_segment_fixed_size'))
                  and row['workgroup_barriers'] == '2', 'matrix work or synchronization changed')
            check([row[f] for f in ('read_sites','write_sites','read_bytes_per_lane','write_bytes_per_lane')] ==
                  ['24' if m in (2,4) else '48','8','384','128'], 'LDS traffic')
            if m:
                check(all(row[f] == '0' for f in sched.FIELDS[6:11]), 'spill or private storage')
        check(re.fullmatch('[a-f0-9]{64}', both['sha256']) and
              both['sha256'] not in (base['sha256'],scheduling['sha256']) and
              int(both['vgpr_count']) == int(scheduling['vgpr_count'])+1 < int(base['vgpr_count']) and
              all(int(both[f]) < int(scheduling[f]) for f in ('text_bytes','waits')), 'combined totals')
    return rows


def table():
    with DATA.open(newline='') as stream:
        return validate(list(csv.DictReader(stream)))


def check_switch(work):
    preamble = lds.between((work/W).read_text(), '#if defined(STRATA_TEST_WIDE252)', 'constexpr int Q8K')
    for mode, extra, message in [(-1, [], 'must be 0..4'), (5, [], 'must be 0..4')] + [
            (2, ['-D'+flag+'=1'], 'Use the combined switch alone')
            for flag in (packed.SWITCH, lds.SWITCH, sched.SWITCH)]:
        p = sp.run([os.environ.get('CLANGXX','clang++'),'-E','-x','c++','-D'+SWITCH+'='+str(mode),*extra,'-'],
                   input=preamble,capture_output=True,text=True,cwd=work,timeout=30)
        check(p.returncode and message in p.stderr, 'invalid combined switches accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('strata','inputs','clang'):
        parser.add_argument('--'+name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--csv',action='store_true')
    mode.add_argument('--sanitize',action='store_true')
    mode.add_argument('--check-table',action='store_true')
    args = parser.parse_args()
    check(bool(args.strata) == bool(args.inputs) == bool(args.clang), 'supply all build options together')
    check(not args.csv or args.strata, 'CSV requires a HIP build')
    check(not args.check_table or not args.strata, 'omit build options with a table check')
    with tempfile.TemporaryDirectory() as name, redirect_stdout(sys.stderr if args.csv else sys.stdout):
        tmp = Path(name).resolve()
        work = tmp/'tree'
        work.mkdir()
        if args.strata:
            env = q.staged.environment(tmp,args.clang)
            env['GIT_CEILING_DIRECTORIES'] = str(tmp)
            q.head.restore(args.strata.resolve(),work,env)
        apply = overlay(work)
        if args.check_table:
            table()
            print('PASS  four overlays reversed, five modes checked')
            return
        check_switch(work)
        lds.replay(work,args.sanitize,combined=True)
        data = packed.host(work,args.sanitize)
        check(data == packed.TABLE.read_text(), 'packed read baseline changed')
        print('PASS  %d packed reads, %d source bytes'%packed.validate(data))
        if not args.strata:
            table()
            return
        images = lds.compile_wide(tmp,work,env,args.clang,args.inputs.resolve(),apply,SWITCH,
                                  (1,2,3,4),sched.inspect,explicit_control=True)
        actual = validate(collect(images))
        packed.ir_alignment(tmp,work,env,args.clang,switch=SWITCH,modes=range(5),packed_control=True)
        verify_ir([lds.wide_ir(tmp,work,env,args.clang,SWITCH,m) for m in (1,2)])
        print('PASS  isolated pair changed 2 of 19 kernels, combined builds changed 16')
        if not args.csv:
            check(actual == table(), 'compiled results changed')
    if args.csv:
        writer = csv.DictWriter(sys.stdout,FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(actual)


if __name__ == '__main__':
    main()
