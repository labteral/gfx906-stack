"""Read the Q6_K entry points of a full HIP ds4_iq.cu assembly file."""
import argparse
import csv
import re
import sys
from pathlib import Path

from maya_anchor135 import DATA, require

OUT = DATA / 'maya-q6-isa.csv'
SYMBOL = re.compile(r'(mv_rows_kernel|mv_kernel|mv_q6k_lpr8_kernel|f16_rows_kernel)I((?:L[ib]\d+E)+)EEv')
KIND = {14: 'control', 0x140006: 'packed'}
META = ['vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size']
FIELDS = ['kernel', 'columns', 'variant', *META, 'code_bytes', 'loads', 'vm_waits', 'dot4', 'alignbits']


def shape(name):
    match = SYMBOL.search(name)
    if not match:
        return
    op, params = match.groups()
    args = list(map(int, re.findall(r'L[ib](\d+)E', params)))
    cols = 0
    if op == 'mv_q6k_lpr8_kernel':
        # The original HIP source only has one type in this specialization.
        cols, kind = (args + [14])[:2]
        family = 'lanes8'
    elif op == 'f16_rows_kernel':
        kind, = args
        family = 'prompt'
    elif op == 'mv_kernel':
        kind, cols, wide = args
        if wide:
            return
        family = 'mv'
    else:
        kind, cols, rows, wide, hold = args
        if wide:  # wide loads are only selected at runtime for Q8_0
            return
        family = f'rows{rows}_' + ('hold' if hold else 'reload')
    if kind == 0x162006:  # Whole-row variant. The loader uses a distinct private type.
        return family, cols, 'packed'
    if kind in KIND:
        return family, cols, KIND[kind]


def read_asm(path):
    # Limit storage to the relevant functions. A full assembly file is large.
    data, names = {}, {}
    active = meta = None
    target = False
    with path.open() as stream:
        for line in stream:
            if '.amdgcn_target' in line:
                target = bool(re.search(r'amdgcn-amd-amdhsa-(?:unknown-)?gfx906[":]', line))
            if line.startswith('_Z') and ':' in line:
                name = line.partition(':')[0]
                active = shape(name)
                if active:
                    require(active not in data, 'duplicate entry point')
                    names[name] = active
                    data[active] = dict(loads=0, vm_waits=0, dot4=0, alignbits=0, calls=0)
            elif active:
                row = data[active]
                ins = line.partition(';')[0].strip()
                if ins.startswith(('global_load_', 'flat_load_')):
                    row['loads'] += 1
                if ins.startswith('s_waitcnt') and 'vmcnt' in ins:
                    row['vm_waits'] += 1
                if ins.startswith('v_dot4_i32_i8'):
                    row['dot4'] += 1
                if ins.startswith('v_alignbit_b32'):
                    row['alignbits'] += 1
                if ins.startswith('s_swappc_b64'):
                    row['calls'] += 1
                if line.startswith('; codeLenInByte = '):
                    row['code_bytes'] = int(line.split('=')[1])
                    active = None
            if line.startswith('    .name:'):
                meta = names.get(line.split()[-1])
            elif meta and line.startswith('    .'):
                key, _, val = line.strip()[1:].partition(':')
                if key in META + ['wavefront_size']:
                    data[meta][key] = int(val)
                if key == 'wavefront_size':
                    meta = None
    require(target, 'expected a gfx906 target')
    return data


def pairs(data):
    for (family, cols, mode), row in sorted(data.items()):
        require(row['wavefront_size'] == 64, 'wavefront width')
        require(row['calls'] == 0, 'unresolved device calls: include the ROCm device libraries')
        yield dict(kernel=family, columns=cols, variant=mode,
                   **{k: row[k] for k in FIELDS[3:]})


def check(table):
    expected = {'prompt': [0], 'mv': [1,4,5,6,8,16], 'lanes8': [1,2,3,4,6],
                'rows1_hold': [1,2,3,4,6], 'rows2_hold': [1,2,3,4,6,8],
                'rows2_reload': [1,2,3,4,6], 'rows4_hold': [8], 'rows4_reload': [1,2,3,4,6]}
    want = [(k, c, mode) for k in sorted(expected) for c in expected[k] for mode in KIND.values()]
    require([(r['kernel'], int(r['columns']), r['variant']) for r in table] == want, 'incomplete Q6_K coverage')
    for r in table:
        require(all(int(r[f]) >= 0 for f in FIELDS[3:]), 'negative count')
        require(all(int(r[f]) > 0 for f in ('vgpr_count','sgpr_count','code_bytes','loads')), 'empty kernel')
    for a, b in zip(table[::2], table[1::2]):
        require(a['dot4'] == b['dot4'], 'changed dot product count')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assembly', type=Path, help='assembly from the opt-in build, both paths')
    parser.add_argument('--baseline', type=Path, help='also compare the original build')
    parser.add_argument('--csv', action='store_true', help='print fresh measurements')
    opt = parser.parse_args()
    require(bool(opt.assembly) or not (opt.baseline or opt.csv), 'supply --assembly')
    if opt.assembly:
        rows = list(pairs(read_asm(opt.assembly)))
        check(rows)
        if opt.baseline:
            original = list(pairs(read_asm(opt.baseline)))
            require(original == rows[::2], 'control resources changed in the opt-in build')
        if opt.csv:
            out = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
            return
    with OUT.open() as stream:
        table = list(csv.DictReader(stream))
    check(table)
    if opt.assembly:
        require([{k: str(v) for k, v in r.items()} for r in rows] == table, 'compiler output changed')
    print(f'PASS  {len(table)//2} pairs of gfx906 HIP entry points')


if __name__ == '__main__':
    main()
