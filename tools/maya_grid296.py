#!/usr/bin/env python3
"""Check persistent down and gate/up kernels and model ROCm 7.2.4 grid caps on a 60-CU gfx906."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import require
import maya_down293 as down
import maya_group261_counts as grouping
import maya_perm292 as gate
import maya_pick271 as pick
from maya_policy import IQ1, LAYERS, size

TRIAL = 'grid296'
CAP = 'cap297'
TARGETS = {symbol: key for symbol, key in down.TARGETS.items() if key == ('IQ1_S', 4)}
GATE_TARGETS = {symbol: n for symbol, n in gate.TARGETS.items() if n == 4}
CSV = pick.elf.DATA / 'maya-grid296.csv'
PATHS = pick.elf.DATA / 'maya-grid296-paths.csv'
CUS, SIMD, WAVE, THREADS = 60, 4, 64, 256


def load(arm=TRIAL):
    require(arm in (TRIAL, CAP), 'unknown grid trial')
    if arm == TRIAL:
        rows, paths = down.read(CSV), down.read(PATHS)
        base, tables, delta = down.CODE, down.load(), 3
        fields = dict(arm=arm, vgpr=48, sgpr=63, instructions=545, waits=31,
                      code_bytes=3112, loop_instructions=177)
    else:
        rows, paths = (down.read(pick.elf.DATA / f'maya-{CAP}{suffix}.csv') for suffix in ('', '-paths'))
        base, tables, delta = gate.GATE, gate.load(), 4
        fields = dict(arm=arm, vgpr=64, sgpr=82, instructions=1108, waits=46,
                      code_bytes=6184, loop_instructions=270)
    for result, ref in zip((rows, paths), tables, strict=True):
        expected = [r for r in ref if r['capacity'] == 4 and r['arm'] == base]
        require(result[:len(expected)] == expected and len(result) == len(expected)*2, base + ' control')
    control, trial = rows
    require(re.fullmatch('[a-f0-9]{64}', trial['normalized_sha256']) and
            trial['normalized_sha256'] != control['normalized_sha256'] and
            trial == dict(control, **fields, normalized_sha256=trial['normalized_sha256']),
            'four-slot resource or instruction mismatch')
    for before, after in zip(paths[:4], paths[4:], strict=True):
        require(after == dict(before, arm=arm, instructions_min=before['instructions_min']+delta,
                              instructions_max=before['instructions_max']+delta), 'four-slot path drift')
    return rows, paths


def inspect_gate(label, n, body, pc, length, loop):
    if label == gate.GATE:
        return gate.verify_fill(label, n, body, pc, length, loop)
    require(label == CAP and n == 4, 'unexpected eager gate kernel')
    gate.addr.verify_setup(gate.BASE, n, body, pc, length, loop)
    code, edges, _, head = gate._dot_graph(body, pc, length)
    ops = [op for op, _, _ in code]
    start, end = ops.index('s_getpc_b64'), ops.index('s_branch')
    pre = ops[start:end]
    require(end < head and ops[start-1] == 's_cbranch_scc1' and max(edges[start-1]) > end and
            all(edges[i] == {i+1} for i in range(start, end)) and
            pre.count('s_getpc_b64') == pre.count('global_load_dwordx4') == pre.count('ds_write_b128') == 2 and
            pre.count('v_perm_b32') == 8 and 's_barrier' not in pre, 'eager gate selector fill')
    return 8


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)

    def inspect(label, n, *args):
        down.inspect(down.CODE, n, *args, eager=label == TRIAL)

    require(arm in (TRIAL, CAP) and len(TARGETS) == len(GATE_TARGETS) == 1, 'unexpected grid trial')
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'expected a single changed IQ image')
    first, second = original.with_suffix('.co'), candidate.with_suffix('.co')
    require(first.stat().st_size == second.stat().st_size and
            pick.elf.outer(original.read_bytes(), first.read_bytes()) ==
            pick.elf.outer(candidate.read_bytes(), second.read_bytes()), 'changed host or image size')
    paths = []
    if arm == TRIAL:
        pick.check_host(root, tool, obj, TRIAL, down.CODE, TARGETS)
        regs = {('IQ1_S', 4): (57, 48, 64, 63)}
        a, b, grids = pick.compare_images(tool, first, second, arm, TARGETS, regs)
        rows = [*pick.metrics(tool, first, a, down.CODE, grids, TARGETS, paths, inspect=inspect),
                *pick.metrics(tool, second, b, TRIAL, grids, TARGETS, paths, inspect=inspect, offsets=(0, 4096))]
    else:
        pick.check_host(root, tool, obj, CAP, gate.GATE, GATE_TARGETS)
        a, b, grids = pick.compare_images(tool, first, second, arm, GATE_TARGETS,
                                          {4: (71, 64, 85, 82)}, rsrc={4: (10, 10)})
        table = grids['_ZL13iq1s_grid_gpu'][0]
        rows = [*gate.step.metrics(tool, first, a, table, gate.GATE, paths, inspect_gate, targets=GATE_TARGETS),
                *gate.step.metrics(tool, second, b, table, arm, paths, inspect_gate, targets=GATE_TARGETS,
                                   offsets=(0, 4096))]
    for actual, expected in zip((rows, paths), load(arm), strict=True):
        require(pick.to_csv(actual) == pick.to_csv(expected), arm + ' linked table drift')


def limits(vgpr, sgpr, shared, *, reserved=None):
    """Fixed gfx906, four wave64s per block, no dynamic LDS or WGP mode."""
    require(0 < vgpr <= 256 and 0 < sgpr <= 102 and 0 < shared <= 65536, 'kernel resources')
    rounded = (vgpr+3)//4*4
    allocated = rounded if reserved is None else reserved
    require(rounded <= allocated <= 256 and allocated % 4 == 0, 'encoded VGPR count')
    # ROCm 7.2.4 hip_platform.cpp uses the note counts. Check the
    # descriptor bound separately, including the 68-register wide layout.
    v = 256 // rounded
    s = 800 // ((sgpr+15)//16*16)
    lds = 65536 // shared
    blocks = min(lds, SIMD * min(8, v, s) * WAVE // THREADS)
    require(blocks <= 256 // allocated, 'descriptor constrains HIP estimate')
    return dict(vgpr=vgpr, rounded_vgpr=rounded, reserved_vgpr=allocated, sgpr=sgpr,
                lds_bytes=shared, vgpr_limit=v, sgpr_limit=s, lds_limit=lds,
                blocks_per_cu=blocks, grid_blocks=blocks*CUS)


def check_visits(stream, census):
    """Check that the smallest replayed live grid fills every modeled block."""
    visits, groups = Counter(), Counter()
    i = 0
    while i < len(stream):
        w = stream[i]
        end = i+1+6*w
        require(2 <= w <= 8 and end <= len(stream), 'private window')
        labels = stream[i+1:end]
        n = max(labels)
        require(n <= 6*w and set(labels) - {0} == set(range(1, n+1)), 'group ordinal')
        if w <= 6:
            require(n >= 2, 'fewer than two live groups')
        visits[w] += 1
        groups[w] += n
        i = end
    for field, counts in (('visits', visits), ('groups', groups)):
        require(dict(counts) == {r['width']: r[field] for r in census}, 'private '+field)


def scenarios(trace=None):
    """Conditional launch and work counts. No HIP device, execution or timing."""
    census = grouping.load()
    if trace is not None:
        stream = bytearray()
        require(grouping.replay(trace, stream) == census, 'private group totals')
        check_visits(stream, census)
    windows = Counter()
    for r in census:
        if 2 <= r['width'] <= 6:
            windows[max(4, r['width'])] += r['windows']
    iq1_layers = sum(size(i) == IQ1 for i in range(LAYERS))
    require((LAYERS, iq1_layers, sum(windows.values())) == (40, 28, 1642), 'replay scope')
    work = pick.workload()
    trial, paths = load()
    base_rows, base_paths = down.load()
    down_rows = (base_rows + trial[1:], base_paths + paths[4:])
    trial, paths = load(CAP)
    base_rows, base_paths = gate.load()
    gate_rows = (base_rows + trial[1:], base_paths + paths[4:])
    for role, module, layers, (kernels, branches) in (
            ('gate_up', gate, LAYERS, gate_rows), ('down', down, iq1_layers, down_rows)):
        loops = {(r['arm'], r['capacity'], r['live']): r['instructions_min'] for r in branches}
        for r in kernels:
            n, arm = r['capacity'], r['arm']
            visits = windows[n]*layers
            bins = [z for z in work if z['capacity'] == n and (role == 'gate_up' or z['format'] == 'IQ1_S')]
            groups = sum(z['groups'] for z in bins)
            items = groups * module.ITEMS
            counts = {k: sum(z[f'live_{k}'] for z in bins) for k in range(1, n+1)}
            require(sum(counts.values()) == groups and groups >= 2*visits, 'group coverage')
            resources = limits(r['vgpr'], r['sgpr'], r['lds_bytes'], reserved=68 if arm == down.WIDE else None)
            # Each selected visit in the private replay had at least two
            # groups. The public totals by themselves cannot prove this.
            require(resources['grid_blocks'] <= 2*module.ITEMS, 'grid exceeds replay floor')
            fills = resources['grid_blocks'] * visits
            per_wave = sum(loops[arm, n, k]*count for k, count in counts.items()) / groups
            yield dict(projection=role, arm=arm, capacity=n, **resources, visits=visits, groups=groups,
                       items=items, table_fills=fills, items_per_fill=f'{items/fills:.3f}',
                       loop_per_item=f'{per_wave*module.PASSES*module.WAVES:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='optional private group-floor check')
    sys.stdout.write(pick.to_csv(list(scenarios(parser.parse_args().trace))))
