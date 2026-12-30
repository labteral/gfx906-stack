#!/usr/bin/env python3
"""Check the linked IQ1_S and IQ2_XXS reduction variants without running the engine."""
import csv
import io
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import maya_perm255 as elf
from maya_anchor135 import require

CSV = elf.DATA / 'maya-fold258.csv'
ARMS = ('gate258', 'down258', 'fold258')


def targets(mode):
    require(mode in ARMS, 'expected gate, down or both')
    prefix = '_ZN4maya3ds44gguf2iq12_GLOBAL__N_1'
    suffix = 'EEEvNS2_4ArgsEi'
    names = {}
    for typ, fmt in ((19, 'IQ1_S'), (16, 'IQ2_XXS')):
        for n in elf.WIDTHS:
            ps = int(typ == 19)
            head = f'_kernelILi{typ}ELi{n}ELi1ELb0ELi'
            if mode != 'down258':
                rw = 1 if ps else 2
                tag = '14gate_up' + head + f'{rw}ELi0ELb{ps}ELb{1-ps}'
                names[prefix + tag + suffix] = 'gate', fmt, n, rw
            if mode != 'gate258':
                rw = 2 if not ps and n == 1 else 4
                tag = '11down' + head + f'{rw}ELb{ps}ELb{int(rw==4)}'
                names[prefix + tag + suffix] = 'down', fmt, n, rw
    return names


def metrics(tool, co, kernels, selected, grids, arm):
    for name, pc, code, fields, body, ops in elf.disassemble(tool, co, kernels, selected):
        proj, fmt, n, rw = selected[name]
        grid = '_ZL13iq1s_grid_gpu' if fmt == 'IQ1_S' else '_ZL11iq2xxs_grid'
        delays = [int(x) + 1 for x in re.findall(r'^\s*s_nop (\d+)', body, re.M)]
        require(len(delays) == ops['s_nop'], 'nop encoding')

        def count(prefix):
            return sum(c for op, c in ops.items() if op.startswith(prefix))
        yield dict(arm=arm, projection=proj, format=fmt, capacity=n, lanes=32//rw, code_bytes=len(code),
                   instructions=sum(ops.values()), waits=ops['s_waitcnt'], nops=len(delays), nop_slots=sum(delays),
                   swizzles=ops['ds_swizzle_b32'], dpp_adds=ops['v_add_f32_dpp'], shift4=body.count('row_shl:4'),
                   rotate8=body.count('row_ror:8'), adds=count('v_add_f32'), dots=ops['v_dot4_i32_i8'],
                   fma=count('v_fma'), vector_loads=count(('global_load', 'flat_load')), lds_reads=count('ds_read'),
                   barriers=ops['s_barrier'], vgpr=int(fields['vgpr_count']), sgpr=int(fields['sgpr_count']),
                   lds_bytes=int(fields['group_segment_fixed_size']), private_bytes=int(fields['private_segment_fixed_size']),
                   spills=int(fields['vgpr_spill_count']) + int(fields['sgpr_spill_count']),
                   normalized_sha256=elf.normalized(code, pc, body, grids[grid][0]))


def compare(tool, first, second, mode):
    selected = targets(mode)
    a, b = [elf.image(tool, co, False) for co in (first, second)]
    require(a.keys() == b.keys() and selected.keys() <= a.keys(), 'IQ image inventory')
    grids = elf.constants(tool, first)
    require(grids == elf.constants(tool, second), 'IQ tables')
    addresses = {addr for addr, _ in grids.values()}
    adjusted = 0
    for name, left in a.items():
        right = b[name]
        require(left[1][0] == right[1][0] and elf.descriptor(left) == elf.descriptor(right) and left[2] == right[2],
                'descriptor or launch metadata changed')
        if name not in selected:
            adjusted += elf.unchanged(left[0], right[0], addresses)
    print(f'PASS  {mode} {len(a)-len(selected)} unaffected kernels, {adjusted} table references', file=sys.stderr)
    return [*metrics(tool, first, a, selected, grids, 'block'),
            *metrics(tool, second, b, selected, grids, 'fold258')]


def validate(rows, mode='fold258'):
    expected = list(targets(mode).values())
    size = len(expected)
    require(len(rows) == 2*size, 'one row per kernel per build')
    for (proj, fmt, n, rw), left, right in zip(expected, rows[:size], rows[size:], strict=True):
        require((left['arm'], right['arm']) == ('block', 'fold258'), 'arm order')
        outputs = (2 if proj == 'gate' else 1) * n
        for row, active in ((left, False), (right, True)):
            require((row['projection'], row['format'], int(row['capacity']), int(row['lanes'])) ==
                    (proj, fmt, n, 32//rw), 'dispatch shape')
            require(int(row['private_bytes']) == int(row['spills']) == 0 and int(row['barriers']) == 2,
                    'resources')
            moved = int(active) * outputs
            require(int(row['rotate8']) == (moved if rw <= 2 else 0) and int(row['shift4']) == moved, 'lane controls')
            require(int(row['dpp_adds']) == 2*outputs + moved + int(row['rotate8']), 'DPP coverage')
            steps = (32//rw).bit_length() - 1
            require(int(row['swizzles']) + int(row['dpp_adds']) == outputs*steps,
                    'exchange count')
            require(int(row['dots']) == outputs*8 and re.fullmatch('[a-f0-9]{64}', row['normalized_sha256']), 'body')
            require(0 < int(row['nops']) <= int(row['nop_slots']) <= 2*int(row['nops']), 'padding')
        for k in ('vgpr', 'sgpr', 'lds_bytes', 'adds', 'fma', 'vector_loads', 'lds_reads'):
            require(left[k] == right[k], 'changed ' + k)
        for k in ('code_bytes', 'instructions', 'waits'):
            require(int(right[k]) < int(left[k]), 'expected fewer ' + k)
        require((int(right['nop_slots']) < int(left['nop_slots'])) == (proj == 'gate'), 'delay tradeoff')


def verify_images(root, cc, env, original, candidate, left, right, obj):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    mode = candidate.name.removeprefix('maya-ds4-')
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'changed more than IQ image')
    first, second = [path.with_suffix('.co') for path in (original, candidate)]
    require(elf.outer(original.read_bytes(), first.read_bytes()) ==
            elf.outer(candidate.read_bytes(), second.read_bytes()), 'changed host or another image')
    elf.host_check(tool, obj, set(targets(mode)), False, switches=())
    rows = compare(tool, first, second, mode)
    validate(rows, mode)
    # Once table addresses are resolved, the individual build must yield
    # the very same kernel bytes as its projection in the combined build.
    table = load()
    wanted = {proj for proj, *_ in targets(mode).values()}
    actual = io.StringIO()
    writer = csv.DictWriter(actual, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    require(list(csv.DictReader(io.StringIO(actual.getvalue()))) == [r for r in table if r['projection'] in wanted],
            'fold258 compiler table drift')


def load():
    with CSV.open() as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    return rows


if __name__ == '__main__':
    load()
    print('PASS  fold258 IQ1_S and IQ2_XXS, 16 kernel pairs')
