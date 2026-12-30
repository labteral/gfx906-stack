#!/usr/bin/env python3
"""Verify the paired down accumulators in a linked gfx906 binary without running it."""
import csv
import io
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_fold258 as fold
import maya_perm255 as elf
from maya_anchor135 import require
from maya_dot_loop import dot_loop, dot_paths

CSV = elf.DATA / 'maya-pick271.csv'
STOP = elf.DATA / 'maya-stop272.csv'
PATHS = elf.DATA / 'maya-stop272-paths.csv'
TARGETS = {name: (fmt, n) for name, (_, fmt, n, _) in fold.targets('down258').items() if n in (4, 5, 6)}
REGISTERS = {
    # Six selected kernels. VGPR and SGPR allocation before and after the edit.
    ('IQ1_S', 4): (47, 46, 66, 65), ('IQ1_S', 5): (60, 58, 68, 67), ('IQ1_S', 6): (61, 60, 70, 69),
    ('IQ2_XXS', 4): (47, 47, 44, 43), ('IQ2_XXS', 5): (48, 49, 46, 45), ('IQ2_XXS', 6): (51, 51, 48, 47),
}


EARLY = {name: key for name, key in TARGETS.items() if key[0] == 'IQ1_S' or key[1] == 4}
STOP_REGISTERS = {
    ('IQ1_S', 4): (47, 47, 66, 64), ('IQ1_S', 5): (60, 60, 68, 66), ('IQ1_S', 6): (61, 62, 70, 68),
    ('IQ2_XXS', 4): (47, 45, 44, 41),
}


def spec(arm):
    require(arm in ('pick271', 'stop272'), 'unknown paired kernel')
    return (EARLY, STOP_REGISTERS, STOP) if arm == 'stop272' else (TARGETS, REGISTERS, CSV)


def ranges(arm, fmt, n, paths, *, projections=1):
    for live in range(1, n+1):
        updates = projections * live
        hits = [p for p in paths if p.dots == 8*updates and p.updates == updates]
        reads = 4*projections + live - int(arm == 'stop272')
        loads = 3*projections + 3*live
        require(hits and all(p.loads == loads and p.shared == reads for p in hits),
                'unexpected load counts along a dot path')
        row = dict(arm=arm, format=fmt, capacity=n, live=live, signatures=len(hits),
                   dots=8*updates, fmac=updates, vector_loads=loads, lds_reads=reads)
        for key in ('instructions', 'waits', 'branches'):
            counts = [getattr(p, key) for p in hits]
            row[key+'_min'], row[key+'_max'] = min(counts), max(counts)
        yield row


def metrics(tool, co, kernels, arm, grids, targets=TARGETS, paths=None, *, inspect=None, offsets=(0,)):
    for name, pc, code, fields, body, ops in elf.disassemble(tool, co, kernels, targets):
        fmt, n = targets[name]
        grid = '_ZL13iq1s_grid_gpu' if fmt == 'IQ1_S' else '_ZL11iq2xxs_grid'
        loop = dot_loop(body, pc, len(code))
        if inspect:
            inspect(arm, n, body, pc, len(code), loop, ops)
        if paths is not None and name in EARLY:
            paths.extend(ranges(arm, fmt, n, dot_paths(body, pc, len(code))))

        def count(prefix):
            return sum(c for op, c in loop.items() if op.startswith(prefix))
        require(count('v_dot4') == ops['v_dot4_i32_i8'] and
                count('v_fma') == sum(c for op, c in ops.items() if op.startswith('v_fma')),
                'dot or fused arithmetic outside the loop')
        yield dict(arm=arm, format=fmt, capacity=n, instructions=sum(ops.values()), waits=ops['s_waitcnt'],
                   code_bytes=len(code), loop_instructions=sum(loop.values()), loop_waits=loop['s_waitcnt'],
                   branches=count(('s_branch', 's_cbranch')), selects=count('v_cndmask'),
                   fmac=count('v_fmac_f32'), dots=count('v_dot4'), vector_loads=count(('flat_load', 'global_load')),
                   lds_reads=count('ds_read'), barriers=ops['s_barrier'], vgpr=int(fields['vgpr_count']),
                   sgpr=int(fields['sgpr_count']), lds_bytes=int(fields['group_segment_fixed_size']),
                   private_bytes=int(fields['private_segment_fixed_size']),
                   spills=int(fields['vgpr_spill_count']) + int(fields['sgpr_spill_count']),
                   normalized_sha256=elf.normalized(code, pc, body, grids[grid][0], offsets=offsets))


def compare_images(tool, first, second, arm, targets, registers, *, lds=None, rsrc=None, vgpr_field=None):
    a, b = [elf.image(tool, co, False) for co in (first, second)]
    require(a.keys() == b.keys() and targets.keys() <= a.keys(), 'IQ image inventory')
    grids = elf.constants(tool, first)
    require(grids == elf.constants(tool, second), 'IQ tables')
    addresses = {addr for addr, _ in grids.values()}
    adjusted = 0
    for name, left in a.items():
        right = b[name]
        kd, notes = elf.descriptor(left), left[2]
        if name in targets:
            if lds is not None:
                # The first kernel descriptor word is GROUP_SEGMENT_FIXED_SIZE.
                old, new = lds[targets[name]]
                token = f'.group_segment_fixed_size: {old}'
                require(kd[:4] == old.to_bytes(4, 'little') and notes.count(token) == 1, 'LDS field')
                kd = new.to_bytes(4, 'little') + kd[4:]
                notes = notes.replace(token, f'.group_segment_fixed_size: {new}')
            va, vb, sa, sb = registers[targets[name]]
            for key, old, new in (('vgpr_count', va, vb), ('sgpr_count', sa, sb)):
                token = f'.{key}:     {old}'
                require(notes.count(token) == 1, 'unexpected allocation')
                notes = notes.replace(token, f'.{key}:     {new}')
            # The low six bits of COMPUTE_PGM_RSRC1 encode groups of four VGPRs.
            require(kd[48] & 63 == (va-1)//4, 'VGPR field')
            field = (vb-1)//4 if vgpr_field is None else vgpr_field[targets[name]]
            require((vb-1)//4 <= field < 64, 'insufficient vector allocation')
            kd = kd[:48] + bytes([(kd[48] & 192) | field]) + kd[49:]
            if rsrc is not None:
                # Check both encoded allocation fields independently of the
                # exact register counts in the notes. Preserve every other bit.
                old, new = rsrc[targets[name]]
                word = int.from_bytes(kd[48:50], 'little')
                require((word >> 6) & 15 == old and 0 <= new < 16, 'unexpected scalar allocation field')
                kd = kd[:48] + ((word & ~0x3c0) | (new << 6)).to_bytes(2, 'little') + kd[50:]
        else:
            adjusted += elf.unchanged(left[0], right[0], addresses)
        require(left[1][0] == right[1][0] and kd == elf.descriptor(right) and notes == right[2],
                'descriptor or launch metadata changed')
    print(f'PASS  {arm} {len(a)-len(targets)} unaffected kernels, {adjusted} table references', file=sys.stderr)
    return a, b, grids


def compare(tool, first, second, arm='pick271', paths=None):
    targets, registers, _ = spec(arm)
    a, b, grids = compare_images(tool, first, second, arm, targets, registers)
    return [*metrics(tool, first, a, 'block', grids, targets, paths),
            *metrics(tool, second, b, arm, grids, targets, paths)]


def validate(rows, arm='pick271'):
    targets, registers, _ = spec(arm)
    size = len(targets)
    require(len(rows) == size*2, 'missing pairs')
    for (fmt, n), a, b in zip(targets.values(), rows[:size], rows[size:], strict=True):
        require((a['arm'], b['arm']) == ('block', arm), 'arm order')
        va, vb, sa, sb = registers[fmt, n]
        for r, fmac, v, s in ((a, 2*n, va, sa), (b, n, vb, sb)):
            require((r['format'], int(r['capacity'])) == (fmt, n), 'kernel shape')
            require(int(r['fmac']) == fmac and int(r['dots']) == 8*n, 'incorrect arithmetic sites')
            require(int(r['vgpr']) == v and int(r['sgpr']) == s, 'register counts')
            require(int(r['spills']) == int(r['private_bytes']) == 0 and int(r['barriers']) == 2, 'resources')
            require(int(r['lds_bytes']) == (8192 if fmt == 'IQ1_S' else 2048) + 4*n, 'table size')
            require(int(r['vector_loads']) == 3+3*n and int(r['lds_reads']) == 4+n-int(r['arm']=='stop272'),
                    'loop reads')
            require(0 < int(r['loop_waits']) < int(r['waits']) and
                    0 < int(r['loop_instructions']) < int(r['instructions']), 'loop membership')
            require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest')
        require(int(b['selects']) == int(a['selects']) + 3*n, 'conditional selection')
        for k in ('instructions', 'loop_instructions', 'waits', 'loop_waits', 'branches', 'code_bytes'):
            require(int(a[k]) > int(b[k]), 'expected smaller ' + k)


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm='pick271'):
    targets, _, table = spec(arm)
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'changed more than IQ image')
    first, second = [path.with_suffix('.co') for path in (original, candidate)]
    # pick271 crosses a page boundary. stop272 fits in the same pages and
    # also permits a byte comparison outside the IQ bundle and GNU ID.
    if arm == 'stop272':
        require(elf.outer(original.read_bytes(), first.read_bytes()) ==
                elf.outer(candidate.read_bytes(), second.read_bytes()), 'changed host executable')
    check_host(root, tool, obj, arm, 'iq-off', targets)
    paths = []
    rows = compare(tool, first, second, arm, paths)
    validate(rows, arm)
    require(to_csv(rows) == table.read_text(), arm + ' compiler table drift')
    with PATHS.open() as f:
        expected = [r for r in csv.DictReader(f) if r['arm'] in ('block', arm)]
    require(to_csv(paths) == to_csv(expected), arm + ' branch path drift')


def check_host(root, tool, obj, arm, control, targets):
    baseline = obj.with_name(obj.name.replace(f'-{arm}.o', f'-{control}.o'))
    require(baseline != obj and baseline.exists(), 'missing control object')
    with tempfile.TemporaryDirectory(dir=root) as work:
        host = []
        for source in (baseline, obj):
            dest = Path(work) / source.name
            tool('llvm-objcopy', '--update-section=.hip_fatbin=' + os.devnull, source, dest)
            host.append(dest.read_bytes())
        require(host[0] == host[1], 'changed IQ host object')
    elf.host_check(tool, obj, set(targets), False, switches=())


def to_csv(rows):
    require(rows, 'empty compiler result')
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def load(arm='pick271'):
    with spec(arm)[2].open() as f:
        rows = list(csv.DictReader(f))
    validate(rows, arm)
    return rows


def workload():
    """Conditional coverage of the original grouped launches. No timing model."""
    import maya_reuse as reuse
    src = reuse.read_public()
    reuse.check(src)
    held = [r for r in src if r['scope'] == 'held' and r['policy'] == 'rank131' and r['lane'] != 'cpu']
    rows = []
    for fmt, n in TARGETS.values():
        group = [r for r in held if r['down'] == fmt and 2 <= r['width'] <= 6 and max(4, r['width']) == n]
        bins = [sum(r[f'n{i}'] for r in group) for i in range(1, 7)]
        groups, picks = (sum(r[key] for r in group) for key in ('groups', 'picks'))
        require(sum(bins) == groups and sum(i*v for i, v in enumerate(bins, 1)) == picks and
                not any(bins[n:]), 'unexpected live counts')
        rows.append(dict(format=fmt, capacity=n, groups=groups, picks=picks,
                         **{f'live_{i}': v for i, v in enumerate(bins, 1)}))
    with (CSV.parent / 'maya-group261-work.csv').open() as f:
        counts = [r for r in csv.DictReader(f) if 2 <= int(r['width']) <= 6]
    for n in (4, 5, 6):
        for key in ('groups', 'picks'):
            require(sum(r[key] for r in rows if r['capacity'] == n) ==
                    sum(int(r[key]) for r in counts if max(4, int(r['width'])) == n), 'grouping mismatch')
    return rows


if __name__ == '__main__':
    if sys.argv[1:] == ['--work']:
        data = workload()
        writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    elif len(sys.argv) == 1:
        load()
        print('PASS  pick271 six paired down kernels')
    else:
        sys.exit('Use --work or no arguments')
