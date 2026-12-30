#!/usr/bin/env python3
"""Separate the cost of loading an IQ1_S grid from using its byte selectors."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import require
import maya_addr276 as addr
from maya_dot_loop import _dot_graph
from maya_step273 import TARGETS, elf, pick
import maya_step273 as step

BASE, PACKED, WIDE, GATE = ARMS = ('perm276', 'perm292-fill', 'perm292', 'gate295')
CSV = elf.DATA / 'maya-perm292.csv'
PATHS = elf.DATA / 'maya-perm292-paths.csv'
# Dynamic instructions and wait sites in the first-use branch per wave.
CODE = 'code294'
FILL = {BASE: (94, 8), PACKED: (8, 2), WIDE: (34, 2), CODE: (48, 2), GATE: (48, 2)}
SAVING = {BASE: 0, PACKED: 0, WIDE: 24, GATE: 10}
ITEMS = 2304 // 8
WAVES, PASSES = 256 // 64, 5120 // (32*32)


def registers(arm, n):
    v, s = addr.registers(BASE, n)
    if arm == GATE:
        return v - 3, s + 5
    return v + 5*(arm == WIDE), s - 4*(arm == PACKED)


def verify_fill(arm, n, body, pc, length, loop):
    addr.verify_setup(BASE, n, body, pc, length, loop, selectors=arm == WIDE)
    code, edges, _, _ = _dot_graph(body, pc, length)
    verify_table(arm, code, edges)
    return 8 if arm == GATE else 0


def verify_table(arm, code, edges):
    """Check the same first-use grid layouts in the input and output projections."""
    ops = [op for op, _, _ in code]
    barrier = ops.index('s_barrier')
    writes = [i for i in range(barrier) if ops[i].startswith('ds_write')]
    require(writes, 'missing codebook fill')
    # The loaded flag skips exactly this region on subsequent items. Exclude
    # the test itself, the common prologue and the group ID setup.
    candidates = [(i, max(e)) for i, e in enumerate(edges[:writes[0]]) if len(e) == 2 and
                  writes[-1] < max(e) < barrier and i+1 in e]
    require(len(candidates) == 1, 'ambiguous first-use region')
    branch, end = candidates[0]
    start = branch + 1
    require(ops[branch] == 's_cbranch_scc1' and ops[end] == 's_cmp_ge_i32', 'first-use branch')
    jumps = [j for j in range(start, end) if edges[j] != {j+1}]
    region = ops[start:end]
    if arm == BASE:
        # All 256 lanes read 8 entries at stride 256. The same 11-instruction
        # body executes eight times including its final fallthrough.
        tail = end - 2
        head = tail - 10
        require(jumps == [tail] and edges[tail] == {head, tail+1} and ops[tail] == 's_cbranch_execnz' and
                ops[head] == 'global_load_dword' and ops[tail-3] == 'ds_write_b32', 'packed fill loop')
        region += 7 * ops[head:tail+1]
    elif arm in (CODE, GATE):
        require(not jumps and all(region.count(op) == 8 for op in
                ('v_lshl_add_u32', 'v_lshrrev_b32_e32', 'v_add_u32_e32', 'v_and_b32_e32', 'v_perm_b32')),
                'ternary pair fill')
    else:
        require(not jumps and region.count('v_lshrrev_b32_e32') == 8*(arm == WIDE) and
                region.count('v_and_b32_e32') == 16*(arm == WIDE), 'unrolled grid fill')
    memory = Counter(op for op in region if op.startswith(('global_', 'ds_', 'flat_')))
    expected = (dict(global_load_dword=8, ds_write_b32=8) if arm == BASE else
                dict(global_load_dwordx4=2, ds_write_b128=4 if arm == WIDE else 2))
    require(memory == expected and (len(region), region.count('s_waitcnt')) == FILL[arm], 'grid fill cost')


def compare(tool, first, second, arm):
    require(arm in (PACKED, WIDE, GATE), 'unknown grid layout')
    lds = {n: (old, old + 8192) for n, (_, old) in addr.LDS.items()} if arm == WIDE else None
    # Clang changes bits 6..9 of COMPUTE_PGM_RSRC1 on the wider layout
    # and on the six-entry kernel using the packed pair codes.
    # Check the emitted field separately from the SGPR count in the note.
    rsrc = {n: (10, 12) for n in TARGETS.values()} if arm == WIDE else None
    if arm == GATE:
        rsrc = {n: (10, 10 + (n == 6)) for n in TARGETS.values()}
    return step.compare_pair(tool, first, second, arm, PACKED if arm == GATE else BASE,
                             registers, lds=lds, inspect=verify_fill, rsrc=rsrc)


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm):
    if arm == GATE:
        # The IQ size in the bundle header changes, but the padded extent
        # does not. verify_pair checks that field, zero padding and host bytes.
        require(candidate.with_suffix('.co').stat().st_size -
                original.with_suffix('.co').stat().st_size == 768, 'paired gate IQ extent')
    step.verify_pair(root, cc, env, original, candidate, left, right, obj, arm,
                     PACKED if arm == GATE else BASE, compare, load)


def check(rows, paths):
    keys = [(arm, n) for arm in ARMS for n in TARGETS.values()]
    step.check_gate(rows, paths, keys, registers, ARMS, permutes={a: 24 if a == GATE else 16 for a in ARMS})
    for data, prior in zip((rows, paths), addr.load(), strict=True):
        require([r for r in data if r['arm'] == BASE] == [r for r in prior if r['arm'] == BASE],
                'perm276 control drift')
    baseline = {r['capacity']: r for r in rows if r['arm'] == BASE}
    for r in rows:
        arm, n = r['arm'], r['capacity']
        original = baseline[n]
        delta = SAVING[arm]
        require(r['lds_bytes'] == original['lds_bytes'] + 8192*(arm == WIDE) and
                r['loop_instructions'] == original['loop_instructions'] - delta and
                r['loop_waits'] == original['loop_waits'], 'table storage or loop drift')
        if arm != BASE:
            ins, size = {PACKED: (-12, -44), WIDE: (-5, -40), GATE: (25, 120)}[arm]
            require(r['instructions'] == original['instructions'] + ins and
                    r['code_bytes'] == original['code_bytes'] + size and
                    r['waits'] == original['waits'] + 2 and
                    r['normalized_sha256'] != original['normalized_sha256'], 'unexpected code shape')
    control = {(r['capacity'], r['live']): r for r in paths if r['arm'] == BASE}
    for r in paths:
        ref = control[r['capacity'], r['live']]
        expected = dict(ref, arm=r['arm'])
        for key in ('instructions_min', 'instructions_max'):
            expected[key] -= SAVING[r['arm']]
        require(r == expected, 'expected only a fixed decode saving')


def load():
    rows, paths = step.read(CSV), step.read(PATHS)
    check(rows, paths)
    return rows, paths


def workload(trace=None):
    """Count first-use fills separately from the active eight-row items."""
    import maya_group261_counts as grouping
    census = [r for r in grouping.load() if 2 <= r['width'] <= 6]
    if trace is not None:
        # Privately verify the assumption of one nonempty grouped call per
        # layer visit. No rows, expert IDs or per-prompt counts are exported.
        stream = bytearray()
        require(grouping.replay(trace, stream) == grouping.load(), 'private group totals')
        visits = Counter()
        i = 0
        while i < len(stream):
            w = stream[i]
            end = i + 1 + 6*w
            require(2 <= w <= 8 and end <= len(stream), 'private window')
            if w <= 6:
                require(any(stream[i+1:end]), 'unexpected empty group list')
                visits[w] += 1
            i = end
        require(visits == {r['width']: r['visits'] for r in census}, 'window counts')
    counts = Counter()
    for r in pick.workload():
        n = r['capacity']
        for k in range(1, n+1):
            counts[n, k] += r[f'live_{k}']
    groups = sum(counts.values())
    visits = sum(r['visits'] for r in census)
    require(groups == sum(r['groups'] for r in census) == 605668 and visits == 65680, 'group coverage')
    return visits, counts


def scenarios(trace=None):
    visits, counts = workload(trace)
    items = ITEMS * sum(counts.values())
    paths = {(r['arm'], r['capacity'], r['live']): r for r in load()[1]}
    for blocks in (60, 120, 180):
        # A first live group has 288 row items, enough to reach every block
        # in these three hypothetical grids. Actual occupancy is unknown.
        require(blocks <= ITEMS, 'too many blocks for first group')
        for arm in ARMS:
            setup = loop = waits = 0
            for (n, k), freq in counts.items():
                lead, other = addr.setup(BASE, n)
                path = paths[arm, n, k]
                setup += freq * ITEMS * (lead + (WAVES-1)*other)
                loop += freq * ITEMS * WAVES * PASSES * path['instructions_min']
                waits += freq * ITEMS * (WAVES+1 + WAVES * PASSES * path['waits_min'])
            fill, syncs = FILL[arm]
            first = visits * blocks * WAVES
            total = setup + loop + first * fill
            if arm == BASE:
                original = total
            yield dict(arm=arm, grid_blocks=blocks, visits=visits, items=items, fill_per_wave=fill,
                       fill_per_item=f'{first*fill/items:.3f}', setup_per_item=f'{setup/items:.3f}',
                       loop_per_item=f'{loop/items:.3f}', instructions=f'{total/items:.3f}',
                       wait_sites=f'{(waits+syncs*first)/items:.3f}', saving_pct=f'{100*(original-total)/original:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='optional private trace for the nonempty launch check')
    sys.stdout.write(pick.to_csv(list(scenarios(parser.parse_args().trace))))
