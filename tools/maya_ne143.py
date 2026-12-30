"""Check the optional 2/3-entry DeepSeek HIP selectors and linked gfx906 code."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

from maya_anchor135 import HERE, require
from maya_cpu_offline import DATA, public_tree
from maya_hip_build import build_env, headers, hip_flags
from maya_q6 import FILES, part

PATCH = HERE / 'maya-ne143.patch'
CSV = DATA / 'maya-ne143.csv'
ENV = 'DS4_TEST_NE143'
ARCH = 'gfx906:sramecc+:xnack-'
TARGET = 'hipv4-amdgcn-amd-amdhsa--' + ARCH
FIELDS = ('vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count',
          'group_segment_fixed_size', 'private_segment_fixed_size')


def selectors(tmp, env, source):
    select = part(source, 'static bool ne56()', 'static int tc_rows_mult()')
    (tmp / 'selectors.inc').write_text(select)
    total = 0
    for hip, defined in ((False, 1), (True, None), (True, 0), (True, 1)):
        flags = ['-DMAYA_USE_HIP=1'] if hip else []
        if defined is not None:
            flags += [f'-D{ENV}={defined}']
        sp.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-O1', *flags, '-I', tmp,
                HERE / 'maya_ne143.cpp', '-o', 'select'], cwd=tmp, env=env, check=True)
        for gu, dn in ((None, None), ('0', '0'), ('1', None), (None, '1'), ('1', '1'),
                       ('01', '11'), ('true', '1 '), ('', '')):
            for mid in (False, True):
                values = {ENV: gu, ENV + '_DOWN': dn, 'MAYA_IQ_NE56': None if mid else '0'}
                gate, down = (int(hip and defined == 1 and v == '1') for v in (gu, dn))
                run = sp.run([tmp / 'select', str(gate), str(down), str(int(mid))], cwd=tmp, check=True,
                             text=True, capture_output=True, env=dict(env, **{k: v for k, v in values.items() if v is not None}))
                expect = [f'maya ds4 ne143 selected projection={p} type={t} capacity={n}'
                          for p, t, ok in [('gate_up', 19, gate), ('down', 16, down), ('down', 19, down)]
                          for n in (2, 3) if ok]
                require(sorted(run.stderr.splitlines()) == sorted(expect), 'unexpected selection log')
                require(int(run.stdout) == 5120, 'selector test count')
                total += int(run.stdout)
    print(f'PASS  {total:,} host selector cases, both projection switches and 5/6 fallback', file=sys.stderr)


def shape(name):
    m = re.fullmatch(r'_ZN4maya3ds44gguf2iq12_GLOBAL__N_1(?:14gate_up|11down)_kernelI'
                     r'Li(16|19)ELi([234])ELi([14])ELb([01])ELi([124])E(Li0E)?Lb([01])ELb([01])EEEvNS2_4ArgsEi', name)
    if not m:
        return
    fmt, ne, rp, ahead, rw, epi, ps, pair = m.groups()
    if epi and fmt != '19':
        return
    return ('gate_up' if epi else 'down', 'IQ1_S' if fmt == '19' else 'IQ2_XXS',
            *map(int, (rp, ahead, rw, ps, pair, ne)))


def host_check(tool, obj, wanted, enabled, switches=(ENV, ENV + '_DOWN')):
    require('elf64-x86-64' in tool('llvm-readobj', '-h', obj), 'host ELF')
    data = obj.read_bytes()
    for flag in switches:
        require(((flag + '\0').encode() in data) == enabled, 'host switch ' + flag)
    # These anonymous-namespace kernel handles are local symbols. x86-64
    # PC-relative references use the .data.rel.ro section and a -4 addend.
    symbols = tool('llvm-nm', '-S', obj)
    handles = {int(loc, 16): name for loc, name in re.findall(
        r'^(\w+) 0*8 d (\w+)$', symbols, re.M) if name in wanted}
    require(set(handles.values()) == wanted, 'missing local host handle')
    start, size = re.search(r'^(\w+) (\w+) t __hip_register_globals$', symbols, re.M).groups()
    start, size = int(start, 16), int(size, 16)
    text = tool('llvm-objdump', '-r', obj).split('RELOCATION RECORDS FOR [.text]:\n')[1].split('\n\n')[0]
    lines = text.splitlines()
    registered, launched = set(), set()
    for i, line in enumerate(lines):
        ref = re.fullmatch(r'([a-f0-9]+)\s+R_X86_64_PC32\s+\.data\.rel\.ro\+0x(\w+)', line)
        if not ref:
            continue
        name = handles.get(int(ref[2], 16) + 4)
        if name is None:
            continue
        if start <= int(ref[1], 16) < start + size:
            require('__hipRegisterFunction' in lines[i+2], 'unexpected registration')
            registered.add(name)
        elif 'hipLaunchKernel' in lines[i+1]:
            launched.add(name)
    require(registered == wanted, 'HIP registration coverage')
    require(launched == wanted, 'HIP launch reference mismatch ' + str(sorted(wanted - launched)[:2]))


def normalized(blob, where, body, table, *, offsets=(0,)):
    """Exclude only the expected link-time displacements into a verified table."""
    entries = re.findall(r'^\s*s_getpc_b64\s+s\[(\d+):\d+\]\s+// [\dA-Fa-f]+: [\dA-Fa-f]+\n'
                         r'\s*s_add_u32 s\1, s\1, 0x([a-f0-9]+)\s+// ([\dA-Fa-f]+):', body, re.M)
    require(offsets and len(entries) == body.count('s_getpc_b64') == len(offsets), 'unexpected table reference')
    code = bytearray(blob)
    last = -4
    for (_, delta, pc), offset in zip(entries, offsets, strict=True):
        pc, delta = int(pc, 16), int(delta, 16)
        pos = pc + 4 - where
        require((pc + delta) % 2**32 == table + offset, 'table reference target')
        require(last+4 < pos < len(code)-4 and code[pos:pos+4] == delta.to_bytes(4, 'little'), 'table address literal')
        code[pos:pos+4] = bytes(4)
        last = pos
    return hashlib.sha256(code).hexdigest()


def inspect(tool, obj, enabled, *, selector=shape, expected=None, switches=(ENV, ENV + '_DOWN')):
    fat, co = obj.with_suffix('.fat'), obj.with_suffix('.co')
    tool('llvm-objcopy', '--dump-section', '.hip_fatbin=' + str(fat), obj, os.devnull)
    tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets=' + TARGET,
         '--input=' + str(fat), '--output=' + str(co))
    require(not tool('llvm-nm', '-u', co).strip(), 'unresolved device symbols')
    notes = tool('llvm-readobj', '--file-header', '--notes', co)
    for marker in ('AMDGPU_HSA', 'AMDGCN_GFX906', 'SharedObject', 'amdhsa.kernels:', 'SRAMECC_ON', 'XNACK_OFF'):
        require(marker in notes, 'missing ' + marker)
    meta = {}
    for chunk in notes.split('  - .args:')[1:]:
        fields = dict(re.findall(r'^    \.(\w+):\s+(\S+)', chunk, re.M))
        if selector(fields['name']):
            require(fields['wavefront_size'] == '64' and fields['max_flat_workgroup_size'] == '256', 'kernel shape')
            meta[fields['name']] = fields
    if expected is None:
        expected = 45 if enabled else 15
    require(len(meta) == expected, 'kernel coverage')
    host_check(tool, obj, set(meta), enabled, switches)
    text = tool('llvm-readelf', '-WS', co)
    addr, offset, length = re.search(r'\] \.text\s+PROGBITS\s+(\w+) (\w+) (\w+)', text).groups()
    addr, offset, length = (int(x, 16) for x in (addr, offset, length))
    code = co.read_bytes()[offset:offset+length]
    symbols = tool('llvm-nm', '-S', co)
    tables = {name: int(loc, 16) for loc, name in re.findall(r'^(\w+) \w+ r (\w+)$', symbols, re.M)}
    sizes = {n: (int(loc, 16)-addr, int(size, 16)) for loc, size, n in re.findall(
        r'^(\w+) (\w+) T (\w+)$', symbols, re.M)}
    dis = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + ','.join(meta), co)
    parts = re.split(r'^[0-9a-f]+ <(\w+)>:\n', dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    rows = []
    for name in sorted(meta, key=selector):
        projection, fmt, rp, ahead, rw, ps, pair, ne = selector(name)
        start, n = sizes[name]
        require(0 <= start < start+n <= length, 'symbol extent')
        body = asm[name]
        table = tables['_ZL13iq1s_grid_gpu' if fmt == 'IQ1_S' else '_ZL11iq2xxs_grid']
        digest = normalized(code[start:start+n], start + addr, body, table)
        rows.append(dict(projection=projection, format=fmt, rp=rp, ahead=ahead, rw=rw, persistent=ps, pair=pair,
                         capacity=ne, code_bytes=n, waits=len(re.findall(r'^\s*s_waitcnt\b', body, re.M)),
                         dot4=len(re.findall(r'^\s*v_dot4_i32_i8\b', body, re.M)),
                         **{key: int(meta[name][key]) for key in FIELDS},
                         normalized_sha256=digest))
    return rows


def validate(records):
    rows = list(records)
    require(len(rows) == 45, 'incomplete results')
    seen = set()
    for i in range(0, len(rows), 3):
        triple = rows[i:i+3]
        require([int(r['capacity']) for r in triple] == [2, 3, 4], 'missing capacity')
        combos = {tuple(list(r.values())[:7]) for r in triple}
        require(len(combos) == 1 and not seen.intersection(combos), 'duplicate or mismatched variants')
        seen |= combos
        for r in triple:
            require(r['projection'] in ('gate_up', 'down') and r['format'] in ('IQ1_S', 'IQ2_XXS'), 'bad shape')
            require(int(r['dot4']) == int(r['capacity']) * (16 if r['projection'] == 'gate_up' else 8), 'dot sites')
            require(all(int(r[f]) == 0 for f in ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size')),
                    'unexpected spill or scratch')
            require(all(int(r[f]) > 0 for f in ('vgpr_count', 'sgpr_count', 'group_segment_fixed_size')), 'resources')
            require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest')
        for field in ('code_bytes', 'waits'):
            a, b, c = (int(r[field]) for r in triple)
            require(0 < a < b < c, 'code or wait change')
    for projection, fmt, rw, ps, pair, expected in (
            ('gate_up', 'IQ1_S', '1', '1', '0', [72, 72, 74]),
            ('down', 'IQ1_S', '4', '1', '1', [62, 48, 47]),
            ('down', 'IQ2_XXS', '4', '0', '1', [49, 49, 47])):
        require([int(r['vgpr_count']) for r in rows if tuple(str(v) for v in list(r.values())[:7]) ==
                 (projection, fmt, '1', '0', rw, ps, pair)] == expected, 'reference projection VGPR')
    with (DATA / 'maya-xq134.csv').open() as f:
        widths = list(csv.DictReader(f))
    for task, small, total in [('A1', 1926, 3240), ('B1', 1949, 3405)]:
        counts = {int(r['width']): int(r['rounds']) for r in widths if r['task'] == task}
        require(counts[2] + counts[3] == small and sum(counts.values()) == total, 'logged width count')
    print('PASS  15 shapes, capacities 2/3/4, no spills, logged widths verified', file=sys.stderr)


def build(tmp, opt):
    env = build_env(tmp)
    compile_hip = opt.fetch or opt.inputs is not None
    _, ds = public_tree(tmp, opt.maya, env, compile_hip)
    project = ds.parent.parent
    source = ds / 'ds4_iq.cu'
    original = source.read_bytes()
    require(hashlib.sha256(original).hexdigest() == FILES[source.name], 'unexpected IQ source')

    def apply(patch, *flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, patch],
               cwd=project, check=True, env=env)

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=project)

    def compile_obj(label, *flags):
        obj = tmp / (label + '.o')
        print('Compiling ' + label, file=sys.stderr, flush=True)
        sp.run([*hip, *flags, '-cuid=maya_iq_probe', '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                '-c', 'src/ds4/ds4_iq.cu', '-o', obj], env=env, cwd=project, check=True)
        return obj

    if compile_hip:
        cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
        env['PATH'] = str(cc.parent) + os.pathsep + env['PATH']
        root = headers(tmp, opt.inputs, env)
        hip, _ = hip_flags(cc, root, ARCH)
        print(tool(cc.name, '--version').splitlines()[0], file=sys.stderr)
        base = compile_obj('control')
        baseline = inspect(tool, base, False)
    apply(PATCH)
    selectors(tmp, env, source.read_text())
    if compile_hip:
        disabled = compile_obj('disabled')
        require(disabled.read_bytes() == base.read_bytes(), 'disabled object changed')
        enabled = compile_obj('enabled', '-D' + ENV + '=1')
        results = inspect(tool, enabled, True)
        require(results[2::3] == baseline, 'capacity 4 control changed')
        print(f'PASS  disabled object identical, {len(baseline)} matched NE4 controls, '
              f'{enabled.stat().st_size - base.stat().st_size:+,} object bytes', file=sys.stderr)
    apply(PATCH, '-R')
    require(source.read_bytes() == original, 'reversal failed')
    # Both patches touch ds4_iq.cu. Check composition without enabling either.
    q6 = HERE / 'maya-q6-140.patch'
    for pair in ((q6, PATCH), (PATCH, q6)):
        for path in pair:
            apply(path)
        if pair[0] == q6:
            combined = source.read_bytes()
        else:
            require(source.read_bytes() == combined, 'patch order changes IQ source')
        for path in reversed(pair):
            apply(path, '-R')
        require(source.read_bytes() == original, 'composition reversal')
    print('PASS  both Q6 patch orders and reversal', file=sys.stderr)
    if compile_hip:
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=results[0], lineterminator='\n')
        w.writeheader()
        w.writerows(results)
        if opt.csv:
            sys.stdout.write(out.getvalue())
        else:
            require(out.getvalue() == CSV.read_text(), 'compiler results differ from reference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path, help='local upstream Git repository with the pinned revision')
    parser.add_argument('--clang', default='clang++')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path, help='directory of pinned archives in maya_hip_inputs.csv')
    group.add_argument('--fetch', action='store_true', help='fetch the pinned build inputs')
    parser.add_argument('--csv', action='store_true', help='print new compiler results instead of comparing')
    opt = parser.parse_args()
    if not opt.csv:
        with CSV.open() as f:
            validate(csv.DictReader(f))
    if (opt.fetch or opt.inputs) and not opt.maya:
        parser.error('specify --maya for cross-compilation')
    if opt.csv and not (opt.fetch or opt.inputs):
        parser.error('specify --inputs or --fetch with --csv')
    if opt.maya:
        with tempfile.TemporaryDirectory() as folder:
            build(Path(folder).resolve(), opt)


if __name__ == '__main__':
    main()
