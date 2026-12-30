#!/usr/bin/env python3
"""Verify the linked gfx906 IQ2_XXS sign trial, including the loop containing all dot products."""
from collections import Counter
import csv
import io
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import maya_perm255 as elf
from maya_anchor135 import require
from maya_fold258 import targets

CSV = elf.DATA / 'maya-sign269.csv'
TARGETS = {name: n for name, (_, fmt, n, _) in targets('down258').items() if fmt == 'IQ2_XXS'}


def dot_loop(body, pc, length):
    """Shortest backward branch interval covering every dot, including conditional paths."""
    matches = re.findall(r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ([0-9A-F]{8})', body, re.M)
    code = [(op, int(loc, 16), int(word, 16)) for op, loc, word in matches if pc <= int(loc, 16) < pc+length]
    start = {loc: i for i, (_, loc, _) in enumerate(code)}
    dots = [i for i, (op, _, _) in enumerate(code) if op == 'v_dot4_i32_i8']
    require(dots and len(start) == len(code), 'dot coverage')
    spans = []
    for i, (op, loc, word) in enumerate(code):
        if not op.startswith(('s_branch', 's_cbranch')) or not word & 0x8000:
            continue
        dest = loc + 4 + 4 * ((word & 65535) - 65536)
        require(dest in start, 'branch to unknown address')
        j = start[dest]
        if j <= dots[0] and i >= dots[-1]:
            spans.append((i-j+1, j, i))
    require(spans, 'no backward branch containing all dots')
    size, j, i = min(spans)
    counts = Counter(op for op, _, _ in code[j:i+1])
    require(code[i][0] in ('s_cbranch_execnz', 's_cbranch_scc0'), 'unexpected loop end')
    return size, counts


def metrics(tool, co, kernels, arm, table):
    for key, pc, code, fields, body, ops in elf.disassemble(tool, co, kernels, TARGETS):
        n = TARGETS[key]
        size, loop = dot_loop(body, pc, len(code))
        require(loop['v_dot4_i32_i8'] == ops['v_dot4_i32_i8'] and loop['v_perm_b32'] == ops['v_perm_b32'],
                'dot or permutation outside loop')

        def count(prefix):
            return sum(c for op, c in ops.items() if op.startswith(prefix))
        yield dict(arm=arm, capacity=n, code_bytes=len(code), instructions=sum(ops.values()), waits=ops['s_waitcnt'],
                   loop_instructions=size, loop_waits=loop['s_waitcnt'], loop_mul32=loop['v_mul_lo_u32'],
                   loop_mul24=loop['v_mul_u32_u24_e32'], permutes=ops['v_perm_b32'], dots=ops['v_dot4_i32_i8'],
                   fma=count('v_fma'), adds=count('v_add_f32'), vector_loads=count(('global_load', 'flat_load')),
                   lds_reads=count('ds_read'), barriers=ops['s_barrier'], vgpr=int(fields['vgpr_count']),
                   sgpr=int(fields['sgpr_count']), lds_bytes=int(fields['group_segment_fixed_size']),
                   private_bytes=int(fields['private_segment_fixed_size']),
                   spills=int(fields['vgpr_spill_count']) + int(fields['sgpr_spill_count']),
                   normalized_sha256=elf.normalized(code, pc, body, table))


def compare(tool, first, second):
    a, b = [elf.image(tool, co, False) for co in (first, second)]
    require(a.keys() == b.keys() and TARGETS.keys() <= a.keys(), 'IQ image inventory')
    grids = elf.constants(tool, first)
    require(grids == elf.constants(tool, second), 'IQ tables')
    table, data = grids['_ZL11iq2xxs_grid']
    require(len(data) == 2048 and set(data) == {8, 25, 43}, 'unexpected IQ2_XXS grid')
    addresses = {addr for addr, _ in grids.values()}
    adjusted = 0
    for name, left in a.items():
        right = b[name]
        n = TARGETS.get(name)
        kd, notes = elf.descriptor(left), left[2]
        if n == 6:
            # COMPUTE_PGM_RSRC1.SGPRS increases by one encoded step.
            require(kd[48:50] == b'\x4c\x01', 'SGPR field')
            kd = kd[:48] + b'\x8c' + kd[49:]
        if n in (4, 5, 6):
            sg = 36 + 2*n
            notes = notes.replace(f'.sgpr_count:     {sg}', f'.sgpr_count:     {sg+1}')
        if n in (4, 6):
            vg = 39 + 2*n
            notes = notes.replace(f'.vgpr_count:     {vg}', f'.vgpr_count:     {vg-2}')
        require(left[1][0] == right[1][0] and kd == elf.descriptor(right) and notes == right[2],
                'descriptor or launch metadata changed')
        if not n:
            adjusted += elf.unchanged(left[0], right[0], addresses)
    print(f'PASS  sign269 {len(a)-len(TARGETS)} unaffected kernels, {adjusted} table references', file=sys.stderr)
    return [*metrics(tool, first, a, 'block', table), *metrics(tool, second, b, 'sign269', table)]


def validate(rows):
    require(len(rows) == 8, 'expected four pairs')
    for n, a, b in zip(elf.WIDTHS, rows[:4], rows[4:], strict=True):
        require((a['arm'], b['arm']) == ('block', 'sign269'), 'arm order')
        for r, perms in ((a, 0), (b, 8)):
            require(int(r['capacity']) == n and int(r['permutes']) == perms and int(r['dots']) == 8*n, 'decode')
            require(int(r['private_bytes']) == int(r['spills']) == 0 and int(r['barriers']) == 2, 'resources')
            require(int(r['lds_bytes']) == 2048+4*n and 0 < int(r['loop_waits']) < int(r['waits']), 'table or waits')
            require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest')
        for key in ('adds', 'fma', 'vector_loads', 'lds_reads'):
            require(a[key] == b[key], 'changed ' + key)
        for key in ('loop_instructions', 'instructions', 'code_bytes'):
            require(int(b[key]) < int(a[key]), 'expected smaller ' + key)
        for key, delta in [('loop_mul32', -8), ('loop_mul24', -4), ('vgpr', -2 if n in (4, 6) else 0),
                           ('sgpr', int(n != 1)), ('waits', {1: 2, 4: 0, 5: 2, 6: 1}[n])]:
            require(int(b[key]) - int(a[key]) == delta, 'unexpected delta in ' + key)
        require(int(b['waits'])-int(a['waits']) == int(b['loop_waits'])-int(a['loop_waits']), 'waits outside loop')


def verify_images(root, cc, env, original, candidate, left, right, obj):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'changed more than IQ image')
    first, second = [path.with_suffix('.co') for path in (original, candidate)]
    require(elf.outer(original.read_bytes(), first.read_bytes()) ==
            elf.outer(candidate.read_bytes(), second.read_bytes()), 'changed host or another image')
    elf.host_check(tool, obj, set(TARGETS), False, switches=())
    rows = compare(tool, first, second)
    validate(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    require(out.getvalue() == CSV.read_text(), 'sign269 compiler table drift')


def load():
    with CSV.open() as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    return rows


if __name__ == '__main__':
    load()
    print('PASS  sign269 IQ2_XXS down, four kernel pairs')
