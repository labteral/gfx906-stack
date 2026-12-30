#!/usr/bin/env python3
"""Compare the three grouping kernels in the pinned Maya Linux gfx906 link."""
import csv
import hashlib
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import maya_perm255 as elf
from maya_cache_replay import require

CSV = elf.DATA / 'maya-group261.csv'
ARMS = {
    'serial': ('moe_win_group_kernel', 32, 1024),
    'parallel261': ('moe_win_group_par_kernel', 128, 128),
    'group261': ('group261_kernel', 64, 1024),
}


def host(tool, obj, name):
    """Require the new handle in registration, the device stub and the journaled launch."""
    slot, = re.findall(r'^(\w+) 0*8 d ' + re.escape(name) + '$', tool('llvm-nm', '-S', obj), re.M)
    refs = tool('llvm-objdump', '-r', obj).split('RELOCATION RECORDS FOR [.text]:\n')[1].split('\n\n')[0]
    lines = refs.splitlines()
    sites = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r'\w+\s+R_X86_64_PC32\s+\.data\.rel\.ro\+0x(\w+)', line)
        if match and int(match[1], 16) + 4 == int(slot, 16):
            sites.append(lines[i+1:i+3])
    require(len(sites) == 3 and sum('__hipRegisterFunction' in b for a,b in sites) == 1 and
            sum('hipLaunchKernel' in a for a,b in sites) == 1 and
            sum('raw_launch' in a and 'MoeWin' in a and 'hipGetLastError' in b for a,b in sites) == 1,
            'missing or unexpected group261 launch')


def metrics(tool, co, kernels, arm):
    key, threads, limit = ARMS[arm]
    name, = [s for s in kernels if key in s]
    info, = elf.disassemble(tool, co, kernels, {name: None}, max_threads=limit, exits=2 if arm == 'group261' else 1)
    _, pc, code, fields, body, ops = info
    args = re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)', kernels[name][2])
    require([a for a in args if not a[2].startswith('hidden_')] == [('0','152','by_value')], 'MoeWin ABI')
    elf.descriptor(kernels[name])

    def count(prefix):
        return sum(n for op, n in ops.items() if op.startswith(prefix))
    if arm == 'group261':
        loop = re.search(r'^\s*s_ff1_i32_b64\b.*?^\s*s_cbranch_scc1\b', body, re.S | re.M)
        require(loop and len(loop[0].strip().splitlines()) == 15 and ops['v_cmp_eq_u64_e64'] == 1 and
                ops['v_readlane_b32'] == 2 and ops['s_bcnt1_i32_b64'] == 1 and
                ops['v_mbcnt_lo_u32_b32'] == ops['v_mbcnt_hi_u32_b32'] == 1 and
                ops['global_load_dwordx2'] == 1 and not count('ds_'), 'unexpected grouping implementation')
    return dict(arm=arm, threads=threads, instructions=sum(ops.values()), code_bytes=len(code),
                waits=ops['s_waitcnt'], barriers=ops['s_barrier'], lds_reads=count('ds_read'),
                lds_writes=count('ds_write'), vgpr=int(fields['vgpr_count']), sgpr=int(fields['sgpr_count']),
                lds_bytes=int(fields['group_segment_fixed_size']), private_bytes=int(fields['private_segment_fixed_size']),
                spills=int(fields['sgpr_spill_count']) + int(fields['vgpr_spill_count']),
                sha256=hashlib.sha256(code).hexdigest())


def compare(tool, original, candidate, obj):
    first, second = [path.with_suffix('.model.co') for path in (original, candidate)]
    gf = original.with_suffix('.glm.co')
    a, b, old = [elf.image(tool, co, False, expected=n) for co,n in ((first,5),(second,6),(gf,567))]
    require(a.keys() < b.keys() and any('stream_fetch_kernel' in n for n in a), 'model image inventory')
    name, = b.keys() - a.keys()
    require('group261_kernel' in name, 'unexpected extra kernel')
    for key in a:
        x, y = a[key], b[key]
        require(x[0][1] == y[0][1] and elf.descriptor(x) == elf.descriptor(y) and x[2] == y[2],
                'changed original model code, descriptor or metadata')
    host(tool, obj, name)
    return [metrics(tool, second, b, arm) if arm == 'group261' else metrics(tool, gf, old, arm) for arm in ARMS]


def load():
    with CSV.open() as f:
        rows = list(csv.DictReader(f))
    require([r['arm'] for r in rows] == list(ARMS), 'missing grouping routine')
    for r in rows:
        arm = r['arm']
        require(re.fullmatch('[a-f0-9]{64}', r['sha256']) and int(r['threads']) == ARMS[arm][1] and
                int(r['spills']) == int(r['private_bytes']) == 0 and
                0 < int(r['instructions']) * 4 <= int(r['code_bytes']) <= int(r['instructions']) * 8,
                'grouping resources')
    require([int(r['barriers']) for r in rows] == [1,2,0] and
            [int(r['lds_bytes']) for r in rows] == [3600,1536,0] and
            int(rows[2]['lds_reads']) == int(rows[2]['lds_writes']) == 0, 'unexpected scratch requirements')
    return rows


def verify_images(root, cc, env, original, candidate, left, right, obj):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [0],
            'expected a single new model image')
    for path, enabled, digest in ((original, False, left[0]), (candidate, True, right[0])):
        data = path.read_bytes()
        require(hashlib.sha256(path.with_suffix('.model.co').read_bytes()).hexdigest() == digest, 'model bundle')
        for marker in (b'DS4_TEST_GROUP261\0', b'DS4_TEST_PAR261\0', b'ds4: group261 mode=%d\n\0'):
            require((marker in data) == enabled, 'unexpected grouping selector')
    rows = compare(tool, original, candidate, obj)
    require([{k: str(v) for k,v in r.items()} for r in rows] == load(), 'grouping ISA drift')
    print('PASS  group261, 32 other images and five original model kernels unchanged', file=sys.stderr)


if __name__ == '__main__':
    load()
    print('PASS  group261 compiler table, three grouping kernels')
