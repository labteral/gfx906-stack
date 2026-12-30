#!/usr/bin/env python3
"""Compare gfx906 gate/up entry loops with and without IQ1_S byte selection."""
from collections import Counter, defaultdict
import csv
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import require
from maya_dot_loop import dot_loop, dot_paths
import maya_perm255 as elf
import maya_pick271 as pick
from maya_stop272 import COUNTS, summarize

CSV = elf.DATA / 'maya-step273.csv'
PATHS = elf.DATA / 'maya-step273-paths.csv'
TARGETS = {k: n for k, n in elf.TARGETS.items() if n in (4, 5, 6)}
CONTROLS = {'step273': 'block', 'perm273': 'perm255'}
ARMS = ('block', 'step273', 'perm255', 'perm273')


def metrics(tool, co, kernels, table, arm, paths, inspect=None, *, targets=TARGETS, offsets=(0,)):
    for key, pc, code, fields, body, ops in elf.disassemble(tool, co, kernels, targets):
        n = targets[key]
        loop = dot_loop(body, pc, len(code))
        fill_perms = (inspect(arm, n, body, pc, len(code), loop) or 0) if inspect else 0
        paths.extend(pick.ranges(arm, 'IQ1_S', n, dot_paths(body, pc, len(code)), projections=2))

        def count(prefix):
            return sum(c for op, c in loop.items() if op.startswith(prefix))
        require(count('v_dot4') == ops['v_dot4_i32_i8'] and count('v_perm') + fill_perms == ops['v_perm_b32'],
                'unexpected dot or permutation outside loop and grid fill')
        yield dict(arm=arm, capacity=n, code_bytes=len(code), instructions=sum(ops.values()),
                   waits=ops['s_waitcnt'], loop_instructions=sum(loop.values()), loop_waits=loop['s_waitcnt'],
                   branches=count(('s_branch', 's_cbranch')), fmac=count('v_fmac_f32'), dots=count('v_dot4'),
                   permutes=count('v_perm'), vector_loads=count(('flat_load', 'global_load')),
                   lds_reads=count('ds_read'), barriers=ops['s_barrier'], vgpr=int(fields['vgpr_count']),
                   sgpr=int(fields['sgpr_count']), lds_bytes=int(fields['group_segment_fixed_size']),
                   private_bytes=int(fields['private_segment_fixed_size']),
                   spills=int(fields['vgpr_spill_count']) + int(fields['sgpr_spill_count']),
                   normalized_sha256=elf.normalized(code, pc, body, table, offsets=offsets))


def registers(arm, n):
    return 66+2*n+2*(arm == 'step273'), 74+2*n-2*(arm in CONTROLS)


def compare_pair(tool, first, second, arm, control, resources, *, lds=None, inspect=None, rsrc=None):
    allocation = {}
    for n in TARGETS.values():
        va, sa = resources(control, n)
        vb, sb = resources(arm, n)
        allocation[n] = va, vb, sa, sb
    a, b, grids = pick.compare_images(tool, first, second, arm, TARGETS, allocation, lds=lds, rsrc=rsrc)
    table = grids['_ZL13iq1s_grid_gpu'][0]
    paths = []
    rows = [*metrics(tool, first, a, table, control, paths, inspect),
            *metrics(tool, second, b, table, arm, paths, inspect)]
    return rows, paths


def compare(tool, first, second, arm):
    return compare_pair(tool, first, second, arm, CONTROLS[arm], registers)


def verify_pair(root, cc, env, original, candidate, left, right, obj, arm, control, compare, load):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'expected a single changed IQ image')
    first, second = [path.with_suffix('.co') for path in (original, candidate)]
    require(elf.outer(original.read_bytes(), first.read_bytes()) ==
            elf.outer(candidate.read_bytes(), second.read_bytes()), 'CLI changed outside IQ')
    elf.host_check(tool, obj, set(TARGETS), False, switches=())
    for actual, expected in zip(compare(tool, first, second, arm), load(), strict=True):
        subset = [r for r in expected if r['arm'] in (control, arm)]
        require(pick.to_csv(actual) == pick.to_csv(subset), arm + ' compiler or path table drift')


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm):
    verify_pair(root, cc, env, original, candidate, left, right, obj, arm, CONTROLS[arm], compare, load)


def check(rows, paths):
    with elf.CSV.open() as f:
        baseline = {(r['arm'], int(r['capacity'])): r for r in csv.DictReader(f)}
    keys = [(a, n) for a in ARMS for n in TARGETS.values()]
    check_gate(rows, paths, keys, registers, CONTROLS)
    for r, (arm, n) in zip(rows, keys, strict=True):
        src = baseline[CONTROLS.get(arm, arm), n]
        for field in ('lds_bytes', 'code_bytes', 'waits', 'instructions', 'normalized_sha256'):
            if arm not in CONTROLS or field == 'lds_bytes':
                require(str(r[field]) == src[field], 'baseline drift')
            elif field != 'normalized_sha256':
                require(r[field] < int(src[field]), 'expected smaller '+field)


def check_gate(rows, paths, keys, resources, early, *, permutes=None):
    require(len(rows) == len(keys), 'missing gate kernels')
    for r, (arm, n) in zip(rows, keys, strict=True):
        require((r['arm'], r['capacity']) == (arm, n), 'gate kernel order')
        require((r['vgpr'], r['sgpr']) == resources(arm, n), 'register counts')
        require(r['spills'] == r['private_bytes'] == 0 and r['barriers'] == 2, 'kernel resources')
        require(r['dots'] == 16*n and r['fmac'] == 2*n and r['vector_loads'] == 6+3*n and r['lds_reads'] == 8+n,
                'loop operations')
        expected = 16*arm.startswith('perm') if permutes is None else permutes[arm]
        require(r['permutes'] == expected and re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']),
                'decoder or code digest')
        require(0 < r['loop_instructions'] < r['instructions'] and 0 < r['loop_waits'] < r['waits'], 'loop bounds')
    kernels = {(r['arm'],r['capacity']): r for r in rows}
    expected = [(a,n,k) for a,n in keys for k in range(1,n+1)]
    require(len(paths) == len(expected), 'gate path coverage')
    for r, (arm,n,k) in zip(paths, expected, strict=True):
        kernel = kernels[arm,n]
        require((r['arm'], r['format'], r['capacity'], r['live']) == (arm, 'IQ1_S', n, k), 'gate path order')
        require(r['signatures'] >= 1 and r['dots'] == 16*k and r['fmac'] == 2*k, 'path arithmetic')
        require(r['vector_loads'] == 6+3*k and r['lds_reads'] == 8+k, 'path loads')
        for field in COUNTS:
            lo, hi = r[field+'_min'], r[field+'_max']
            bound = kernel['branches' if field == 'branches' else 'loop_'+field]
            require(0 < lo <= hi <= bound and (lo == hi or r['signatures'] > 1), 'gate path bounds')
            if arm in early and k == n:
                require(lo == bound, 'full group missed instructions')
        if arm in early:
            require(r['signatures'] == 1 and r['branches_max'] == k+1, 'inactive tests remain')


def read(path):
    with path.open() as f:
        return [{k: v if k in ('arm','format','normalized_sha256') else int(v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


def load():
    rows, paths = read(CSV), read(PATHS)
    check(rows, paths)
    return rows, paths


def weight_paths(paths, arms):
    # The checkpoint uses IQ1_S gate/up for both down formats.
    groups = defaultdict(Counter)
    for r in pick.workload():
        groups['IQ1_S',r['capacity']].update({k: v for k,v in r.items() if k.startswith('live_')})
    return list(summarize(paths, arms, groups))


def weighted():
    return weight_paths(load()[1], ARMS)


if __name__ == '__main__':
    sys.stdout.write(pick.to_csv(weighted()))
