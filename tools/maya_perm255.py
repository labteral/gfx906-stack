"""Verify the linked gfx906 IQ1_S gate/up experiment. No engine execution."""
from collections import Counter
import csv
import io
import re
import struct
import subprocess as sp
import sys

from maya_anchor135 import require
from maya_lane145 import DATA, image
from maya_ne143 import host_check, normalized

CSV = DATA / 'maya-perm255.csv'
WIDTHS = (1, 4, 5, 6)
NAME = ('_ZN4maya3ds44gguf2iq12_GLOBAL__N_114gate_up_kernelILi19ELi{}ELi1ELb0ELi1ELi0ELb1ELb0EEEvNS2_4ArgsEi')
TARGETS = {NAME.format(n): n for n in WIDTHS}


def outer(data, iq):
    """Mask the GNU ID and one IQ bundle including its size and final padding."""
    note = struct.pack('<III4s', 4, 20, 3, b'GNU\0')
    loc, at = data.index(note), data.index(iq)
    require(data.count(note) == data.count(iq) == 1 and loc+36 < at-4096, 'CLI framing')
    tag = b'hipv4-amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-'
    header = data.index(tag, at-4096, at) - 24
    require(struct.unpack_from('<QQQ', data, header) == (4096, len(iq), len(tag)), 'IQ bundle size')
    tail = at + ((len(iq)+4095) & ~4095)
    require(tail <= len(data) and not any(data[at+len(iq):tail]), 'IQ padding')
    return data[:loc+16], data[loc+36:header+8], data[header+16:at], data[tail:]


def constants(tool, co, *, expected=7):
    info = tool('llvm-readelf', '-WS', co)
    addr, start, size = (int(x, 16) for x in re.search(
        r'\] \.rodata\s+PROGBITS\s+(\w+) (\w+) (\w+)', info).groups())
    data = co.read_bytes()[start:start+size]
    tables = {}
    for loc, length, name in re.findall(r'^(\w+) (\w+) r (\w+)$', tool('llvm-nm', '-S', co), re.M):
        pos, n = int(loc, 16)-addr, int(length, 16)
        require(0 <= pos < pos+n <= len(data), 'table bounds')
        tables[name] = (addr+pos, data[pos:pos+n])
    require(len(tables) == expected and len(tables['_ZL13iq1s_grid_gpu'][1]) == 8192, 'IQ tables')
    return tables


def unchanged(left, right, tables):
    """Check all bytes, resolving only link-time PC literals for known tables."""
    pc, a = left
    other, b = right
    require(len(a) == len(b) and not len(a) % 4, 'changed kernel size')
    if a == b:
        # A moved symbol with a PC-relative load needs its displacement updated.
        if pc != other:
            require(not any(x & 0xff80ffff == 0xbe801c00 for x, in struct.iter_unpack('<I', a)),
                    'unadjusted PC reference')
        return 0
    count = 0
    for j in range(0, len(a), 4):
        if a[j:j+4] == b[j:j+4]:
            continue
        require(j >= 8 and a[j-8:j] == b[j-8:j], 'unexpected instruction change')
        get, add, da = struct.unpack_from('<III', a, j-8)
        db, = struct.unpack_from('<I', b, j)
        reg = (get >> 16) & 127
        require(get == 0xbe801c00 | (reg << 16) and add == 0x8000ff00 | (reg << 16) | reg,
                'expected s_getpc_b64 and s_add_u32')
        target = pc + j-4 + da - (1 << 32)
        require(target in tables and target == other + j-4 + db - (1 << 32), 'changed table address')
        count += 1
    return count


def descriptor(row):
    (pc, _), (at, kd), _ = row
    require(len(kd) == 64 and struct.unpack_from('<q', kd, 16)[0] + at == pc, 'descriptor entry')
    return kd[:16] + bytes(8) + kd[24:]


def disassemble(tool, co, kernels, targets, *, max_threads=256, exits=1):
    text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + ','.join(targets), co)
    parts = re.split(r'^[0-9a-f]+ <(\w+)>:\n', text, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2], strict=True))
    require(asm.keys() == targets.keys(), 'expert disassembly')
    for key in targets:
        (pc, code), _, notes = kernels[key]
        fields = dict(re.findall(r'^    \.(\w+):\s+(\d+)$', notes, re.M))
        body = asm[key]
        ops = Counter()
        end = pc
        for op, loc, words in re.findall(r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ((?:[0-9A-F]{8}\b ?)+)', body, re.M):
            addr = int(loc, 16)
            if addr >= pc + len(code):
                continue
            require(addr == end, 'instruction coverage')
            end += 4 * len(words.split())
            ops[op] += 1
        require(end == pc+len(code) and ops['s_endpgm'] == exits, 'incomplete kernel')
        require(fields['wavefront_size'] == '64' and int(fields['max_flat_workgroup_size']) == max_threads, 'wave shape')
        yield key, pc, code, fields, body, ops


def kernel_rows(tool, co, kernels, arm, table):
    for key, pc, code, fields, body, ops in disassemble(tool, co, kernels, TARGETS):
        n = TARGETS[key]
        def count(prefix):
            return sum(c for op, c in ops.items() if op.startswith(prefix))
        yield dict(arm=arm, capacity=n, code_bytes=len(code), instructions=sum(ops.values()),
                   vgpr=int(fields['vgpr_count']), sgpr=int(fields['sgpr_count']),
                   lds_bytes=int(fields['group_segment_fixed_size']), private_bytes=int(fields['private_segment_fixed_size']),
                   spills=int(fields['vgpr_spill_count']) + int(fields['sgpr_spill_count']),
                   permutes=ops['v_perm_b32'], dots=ops['v_dot4_i32_i8'], fma=count('v_fma'),
                   vector_loads=count(('global_load', 'flat_load')), lds_reads=count('ds_read'),
                   barriers=ops['s_barrier'], waits=ops['s_waitcnt'],
                   normalized_sha256=normalized(code, pc, body, table))


def compare(tool, first, second):
    a, b = (image(tool, obj, False) for obj in (first, second))
    require(a.keys() == b.keys() and TARGETS.keys() <= a.keys(), 'IQ kernel inventory')
    grids = constants(tool, first)
    require(grids == constants(tool, second), 'changed quantization tables')
    tables = {loc for loc, data in grids.values()}
    adjusted = 0
    for key in a:
        left, right = a[key], b[key]
        kd, trial = descriptor(left), descriptor(right)
        require(left[1][0] == right[1][0], 'moved descriptor')
        if TARGETS.get(key) == 1:
            # The low six bits of COMPUTE_PGM_RSRC1 encode ceil(VGPR / 4) - 1.
            require(kd[48] & 63 == 17 and trial[48] == kd[48]-2 and kd[:48]+kd[49:] == trial[:48]+trial[49:] and
                    left[2].replace('.vgpr_count:     71', '.vgpr_count:     63') == right[2], 'NE1 allocation drift')
        else:
            require(kd == trial and left[2] == right[2], 'unrelated descriptor or metadata change')
        if key not in TARGETS:
            adjusted += unchanged(left[0], right[0], tables)
    print(f'PASS  {len(a)-len(TARGETS)} unaffected IQ kernels, {adjusted} adjusted table addresses', file=sys.stderr)
    table = grids['_ZL13iq1s_grid_gpu'][0]
    return [*kernel_rows(tool, first, a, 'block', table), *kernel_rows(tool, second, b, 'perm255', table)]


def validate(rows):
    require(len(rows) == 8, 'expected four pairs')
    for n, ref, trial in zip(WIDTHS, rows[:4], rows[4:], strict=True):
        require((ref['arm'], trial['arm']) == ('block', 'perm255'), 'arm order')
        for r, perms in ((ref, 0), (trial, 16)):
            require(int(r['capacity']) == n and int(r['permutes']) == perms and int(r['dots']) == n*16, 'decode')
            require(int(r['spills']) == int(r['private_bytes']) == 0 and int(r['barriers']) == 2, 'resources')
            require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest')
        for k in ('sgpr', 'lds_bytes', 'fma', 'vector_loads', 'lds_reads'):
            require(ref[k] == trial[k], 'changed ' + k)
        require(int(ref['vgpr']) - int(trial['vgpr']) == (8 if n == 1 else 0), 'VGPR delta')
        require(int(trial['waits']) - int(ref['waits']) == {1: 1, 4: -2}.get(n, 0), 'wait delta')
        for k in ('instructions', 'code_bytes'):
            require(int(trial[k]) < int(ref[k]), 'expected smaller body')
    print('PASS  perm255 linked gate/up, four IQ1_S capacities, no spills', file=sys.stderr)


def verify_images(root, cc, env, original, candidate, left, right, obj):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    require(len(left) == len(right) == 33 and [i for i in range(33) if left[i] != right[i]] == [4],
            'changed more than IQ image')
    first, second = (f.with_suffix('.co') for f in (original, candidate))
    require(outer(original.read_bytes(), first.read_bytes()) == outer(candidate.read_bytes(), second.read_bytes()),
            'CLI changed outside IQ')
    host_check(tool, obj, set(TARGETS), False, switches=())
    rows = compare(tool, first, second)
    validate(rows)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    require(out.getvalue() == CSV.read_text(), 'perm255 table drift')


if __name__ == '__main__':
    with CSV.open() as f:
        validate(list(csv.DictReader(f)))
