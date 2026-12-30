#!/usr/bin/env python3
"""Check IQ1_S down row staging and count first-use, setup and loop instructions."""
import argparse
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import require
from maya_dot_loop import _dot_graph
import maya_perm292 as grid
import maya_pick271 as pick
from maya_step273 import read

BASE, PACKED, WIDE, CODE = ARMS = ('stop272', 'down293-8k', 'down293', grid.CODE)
LAYOUT = {BASE: grid.BASE, PACKED: grid.PACKED, WIDE: grid.WIDE, CODE: CODE}
CSV = pick.elf.DATA / 'maya-down293.csv'
PATHS = pick.elf.DATA / 'maya-down293-paths.csv'
TARGETS = {k: v for k, v in pick.EARLY.items() if v[0] == 'IQ1_S'}
ITEMS, WAVES, PASSES = 5120 // 32, 256 // 64, 2304 // (32*8)
VGPR = {BASE: (47, 60, 62), PACKED: (60, 63, 63), WIDE: (61, 63, 66), CODE: (57, 60, 63)}


def resources(arm, n):
    shared = (16384 if arm == WIDE else 8192) + 4*n
    if arm != BASE:
        # Compiled layout includes padding after the five-entry index array.
        shared += 16*n + 4*(n == 5)
    scalar = {BASE: 64, PACKED: 56, WIDE: 59, CODE: 64}[arm] + 2*(n-4)
    return VGPR[arm][n-4], scalar, shared


def setup(arm, n):
    if arm == BASE:
        return (54, 58, 63)[n-4], 41 + 5*(n-4)
    return 55 + 5*(n-4) + int(n == 6 and arm == PACKED), 34 + 5*(n-4)


def inspect(arm, n, body, pc, length, loop, ops, *, eager=False):
    code, edges, inside, head = _dot_graph(body, pc, length)
    if eager:
        require(arm == CODE and n == 4, 'unexpected eager kernel')
        # The two table pointers are dead before group traversal begins.
        # Prologue and table work interleave, so count those reads and
        # writes directly, without assuming the old first-use branch size.
        end = next(i for i, (op, _, _) in enumerate(code) if op == 's_branch')
        pre = [op for op, _, _ in code[:end]]
        require(end < head and pre.count('s_getpc_b64') == pre.count('global_load_dwordx4') == 2 and
                pre.count('ds_write_b128') == 2 and pre.count('v_perm_b32') == 8 and
                's_barrier' not in pre, 'eager selector fill')
    else:
        grid.verify_table(LAYOUT[arm], code, edges)
    staged = arm != BASE
    require(loop['v_perm_b32'] == 8*staged + 4*(arm == CODE) and
            ops['v_perm_b32'] == loop['v_perm_b32'] + 8*(arm == CODE) and
            loop['ds_read_b128'] == n*staged and loop['ds_read_b64'] == 4*(arm == WIDE) and
            loop['ds_read_b32'] == (3+n if arm == BASE else 4*(arm != WIDE)) and
            loop['global_load_dwordx4'] == 2*n*(not staged) and loop['flat_load_dwordx4'] == 2*n*staged and
            loop['global_load_dword'] == n*(not staged) and loop['flat_load_dword'] == 1+n*staged and
            loop['flat_load_ushort'] == 2, 'down load width or permutation count')
    # Every pass reaches the same bottom test. Only its direction changes on pass nine.
    require([i for i in inside if edges[i]-inside] == [head-1] and head in edges[head-1] and
            [op for op, _, _ in code[head-3:head]] == ['s_add_i32', 's_cmp_ge_i32', 's_cbranch_scc1'],
            'down loop exit')
    bars = [i for i, (op, _, _) in enumerate(code) if op == 's_barrier']
    require(len(bars) == 2 and bars[-1] < head, 'missing publication barriers')
    if eager:
        require([entry[0] for entry in code[bars[1]+1:bars[1]+4]] ==
                ['ds_read_b32', 's_waitcnt', 'v_readfirstlane_b32'], 'first entry broadcast')
    for follower, expected in enumerate(setup(arm, n)):
        i, seen, path = bars[0], set(), []
        while i != head:
            require(i not in seen and i not in inside and edges[i], 'unexpected setup path')
            seen.add(i)
            path.append(code[i][0])
            if len(edges[i]) == 1:
                i, = edges[i]
            elif follower and len(path) == 3:
                require(path[-1] == 's_cbranch_execz', 'missing producer mask')
                i, = edges[i] - {i+1}
            else:
                require(i+1 in edges[i], 'grouped fallthrough')
                i += 1
        writes = [] if follower else ['ds_write_b32'] + ['ds_write_b128']*staged
        require(len(path) == expected + 2*eager and path.count('s_waitcnt') == 3-follower-staged+eager and
                path.count('s_barrier') == 2 and path.count('global_load_dword') == 1-follower and
                path.count('ds_read_b32') == 1 and [op for op in path if op.startswith('ds_write')] == writes,
                'grouped row setup')


def compare(tool, first, second, arm):
    require(arm in (PACKED, WIDE, CODE), 'unknown down layout')
    control = PACKED if arm == CODE else BASE
    regs, lds, rsrc = {}, {}, {}
    for key in TARGETS.values():
        n = key[1]
        va, sa, la = resources(control, n)
        vb, sb, lb = resources(arm, n)
        regs[key], lds[key] = (va, vb, sa, sb), (la, lb)
        rsrc[key] = (10, 12 if arm == WIDE else 10)
    # All three wide kernels encode 17 groups of four registers, even
    # though the first two report just 61 and 63 live VGPRs in their notes.
    field = dict.fromkeys(TARGETS.values(), 16) if arm == WIDE else None
    a, b, grids = pick.compare_images(tool, first, second, arm, TARGETS, regs, lds=lds, rsrc=rsrc, vgpr_field=field)
    paths = []
    rows = [*pick.metrics(tool, first, a, control, grids, TARGETS, paths, inspect=inspect),
            *pick.metrics(tool, second, b, arm, grids, TARGETS, paths, inspect=inspect)]
    return rows, paths


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'expected a single changed IQ image')
    # Each comparison crosses a 4096-byte boundary in the linked executable.
    control = PACKED if arm == CODE else BASE
    pick.check_host(root, tool, obj, arm, control, TARGETS)
    first, second = [path.with_suffix('.co') for path in (original, candidate)]
    for actual, expected in zip(compare(tool, first, second, arm), load(), strict=True):
        subset = [r for r in expected if r['arm'] in (control, arm)]
        require(pick.to_csv(actual) == pick.to_csv(subset), arm + ' down compiler or path table drift')


def check(rows, paths):
    for data, ref in ((rows, pick.STOP), (paths, pick.PATHS)):
        require([r for r in data if r['arm'] == BASE] ==
                [r for r in read(ref) if r['arm'] == BASE and r['format'] == 'IQ1_S'], 'stop272 control drift')
    keys = [(arm, fmt, n) for arm in ARMS for fmt, n in TARGETS.values()]
    require([(r['arm'], r['format'], r['capacity']) for r in rows] == keys, 'down order')
    counts = {(r['arm'], r['capacity']): r for r in rows}
    require(len(set(r['normalized_sha256'] for r in rows)) == len(keys), 'missing projection change')
    for r in rows:
        arm, n = r['arm'], r['capacity']
        require((r['vgpr'], r['sgpr'], r['lds_bytes']) == resources(arm, n) and
                r['barriers'] == 2 and r['spills'] == r['private_bytes'] == 0, 'down resources')
        require(r['dots'] == 8*n and r['fmac'] == n and r['branches'] == n+1 and
                r['lds_reads'] == 4+n-(arm == BASE) and r['vector_loads'] == 3+3*n and
                0 < r['loop_instructions'] < r['instructions'] <= r['code_bytes']//4 and
                0 < r['loop_waits'] < r['waits'] and re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']),
                'down arithmetic or loads')
    require([(r['arm'], r['format'], r['capacity'], r['live']) for r in paths] ==
            [(arm, fmt, n, k) for arm, fmt, n in keys for k in range(1, n+1)], 'down path order')
    control = {(r['capacity'], r['live']): r for r in paths if r['arm'] == BASE}
    for r in paths:
        arm, n, k = r['arm'], r['capacity'], r['live']
        require(r['signatures'] == 1 and r['dots'] == 8*k and r['fmac'] == k and
                r['lds_reads'] == 4+k-(arm == BASE) and r['vector_loads'] == 3+3*k and
                r['branches_min'] == r['branches_max'] == k+1, 'down path work')
        for key in ('instructions', 'waits'):
            lo, hi = r[key+'_min'], r[key+'_max']
            bound = counts[arm, n]['loop_'+key]
            require(0 < lo == hi <= bound and (lo == bound) == (k == n), 'down path cost')
            if arm != BASE:
                require(lo < control[n, k][key+'_min'], 'missing saving')
        if arm != BASE:
            require(r['waits_min'] == 2*k+1, 'wait count')
        if arm == CODE:
            require(r['instructions_min'] == 87 + 30*(k-1) - 3*(k == n), 'pair selector path')


def load():
    rows, paths = read(CSV), read(PATHS)
    check(rows, paths)
    return rows, paths


def scenarios(trace=None):
    """Model the affected section at equal grid sizes using one held mix."""
    from maya_policy import size, IQ1, LAYERS
    # The optional replay checks that every width 2..6 visit has a nonempty
    # GPU group list, including the 28 layers with IQ1_S down weights.
    total, _ = grid.workload(trace)
    layers = sum(size(i) == IQ1 for i in range(LAYERS))
    require(total % LAYERS == 0 and layers == 28, 'layer census')
    visits = total // LAYERS * layers
    counts = {(r['capacity'], k): r[f'live_{k}'] for r in pick.workload() if r['format'] == 'IQ1_S'
              for k in range(1, r['capacity']+1)}
    groups = sum(counts.values())
    picks = sum(k*freq for (_, k), freq in counts.items())
    items = groups * ITEMS
    require((visits, groups, picks) == (45976, 430835, 661938), 'output group coverage')
    costs = {(r['arm'], r['capacity'], r['live']): r for r in load()[1]}
    for blocks in (60, 120, 160):
        # Even a single group has enough 32-row items for these grid sizes.
        require(blocks <= ITEMS, 'too many blocks')
        for arm in ARMS:
            start = loop = waits = 0
            for (n, k), freq in counts.items():
                lead, follower = setup(arm, n)
                path = costs[arm, n, k]
                start += freq * ITEMS * (lead + (WAVES-1)*follower)
                loop += freq * ITEMS * WAVES * PASSES * path['instructions_min']
                waits += freq * ITEMS * (1 + WAVES * ((2 if arm == BASE else 1) + PASSES * path['waits_min']))
            first = visits * blocks * WAVES
            fill, syncs = grid.FILL[LAYOUT[arm]]
            work = start + loop + first * fill
            if arm == BASE:
                original = work
            yield dict(arm=arm, grid_blocks=blocks, visits=visits, groups=groups, picks=picks, items=items,
                       fill_per_wave=fill, fill_per_item=f'{first*fill/items:.3f}', setup_per_item=f'{start/items:.3f}',
                       loop_per_item=f'{loop/items:.3f}', instructions=f'{work/items:.3f}',
                       wait_sites=f'{(waits+syncs*first)/items:.3f}', saving_pct=f'{100*(original-work)/original:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='optional private trace for the nonempty launch check')
    sys.stdout.write(pick.to_csv(list(scenarios(parser.parse_args().trace))))
