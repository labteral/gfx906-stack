#!/usr/bin/env python3
"""Check gfx906 row permutations, wait sites and register pressure on two expert routers."""
import csv
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import require

TABLE = Path(__file__).parents[1]/'docs/data/gfx906-dpp195.csv'
MOVES = ('row_mirror', 'row_half_mirror', 'quad_perm:[2,3,0,1]', 'quad_perm:[1,0,3,2]')
ROUTES = ('fast32','fast64','plan32','plan64')


def report(tool, co, name, record, route, variant):
    asm = tool('llvm-objdump', '-d', '--disassemble-symbols='+name, co)
    require(re.findall(r'^[0-9a-f]+ <(\w+)>:', asm, re.M) == [name], 'disassembly scope')
    dpp = [line for line in asm.splitlines() if 'v_mov_b32_dpp' in line]
    if variant == 'dpp195':
        require(len(dpp) == 8 and
                all(move+' row_mask:0xf bank_mask:0xf' in dpp[2*i+j]
                    for i,move in enumerate(MOVES) for j in (0,1)), 'unexpected DPP permutation')
    else:
        require(not dpp, 'DPP in control')
    require(record['vgpr_spill_count'] == record['sgpr_spill_count'] == record['private_segment_fixed_size'] == 0,
            'unexpected spills or scratch')
    return dict(route=route, variant=variant, sha256=record['sha256'], text_bytes=record['text_bytes'],
                vgpr=record['vgpr_count'], sgpr=record['sgpr_count'], bpermute=asm.count('ds_bpermute_b32'),
                moves=len(dpp), waits=len(re.findall(r'\bs_waitcnt\b[^\n]*lgkmcnt',asm)),
                nop_sites=len(re.findall(r'\bs_nop\b',asm)))


def qwen_rows(tool, co, records, variant):
    for path in ROUTES:
        marker = 'fast_kernelILb0E' if path.startswith('fast') else 'plan_kernel'
        key, = [name for name in records if marker in name and 'Li'+path[-2:]+'E' in name]
        yield report(tool, co, key, records[key], path, variant)


def check(row):
    with TABLE.open() as f:
        found = [r for r in csv.DictReader(f) if (r['route'],r['variant']) == (row['route'],row['variant'])]
    require(found == [{k:str(v) for k,v in row.items()}], 'verify compiler record '+str(row))


def verify_qwen(tool, old, new, left, right):
    require(left.keys() == right.keys() and len(left) == 9, 'selector inventory')
    for name in left:
        if 'Li32E' not in name and 'Li64E' not in name:
            require(left[name] == right[name], 'changed generic kernel')
        else:
            for field in ('kernarg_segment_size','group_segment_fixed_size'):
                require(left[name][field] == right[name][field], 'plan ABI or shared memory drift')
    for path, records, label in ((old,left,'select194'),(new,right,'dpp195')):
        for row in qwen_rows(tool,path,records,label):
            check(row)
    print('PASS  four Qwen4 DPP selectors, five unchanged kernels and exact compiler records')


def verify_maya(tool, co, key, record, mode):
    check(report(tool, co, key, record, 'publish64', mode))


def audit():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 11 and len({r['sha256'] for r in rows}) == 11, 'DPP table inventory')
    for path in ('publish64', *ROUTES):
        arms = {r['variant']:r for r in rows if r['route'] == path}
        prior = 'route190' if path == 'publish64' else 'select194'
        require(set(arms) == ({'block',prior,'dpp195'} if path == 'publish64' else {prior,'dpp195'}),
                'DPP table variants')
        a, b = arms[prior], arms['dpp195']
        require(int(a['bpermute'])-int(b['bpermute']) == int(b['moves']) == 8 and int(a['moves']) == 0,
                'DPP instruction substitution')
        require(int(a['waits']) > int(b['waits']) and int(a['vgpr']) >= int(b['vgpr']), 'DPP resources')
        if path == 'publish64':
            require(int(arms['block']['waits']) < int(b['waits']), 'retain original comparison')
    print('PASS  gfx906 DPP compiler reports and controls')


if __name__ == '__main__':
    audit()
