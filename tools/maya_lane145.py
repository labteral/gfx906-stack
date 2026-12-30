"""Reproduce the wave64 index broadcast experiment on a pinned Maya tree."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

import maya_ne143 as iq
from maya_anchor135 import HERE, require
from maya_cpu_offline import DATA, public_tree
from maya_hip_build import build_env, headers, hip_flags

PATCH = HERE / 'maya-lane145.patch'
CSV = DATA / 'maya-lane145.csv'
FLAG = '-DDS4_TEST_LANE145=1'
SHORT = '-DDS4_TEST_NE143=1'


def tool_chain(opt, tmp):
    env = build_env(tmp)
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    env['PATH'] = str(cc.parent) + os.pathsep + env['PATH']

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=tmp)
    return env, cc, tool


def compile_sets(tmp, opt):
    env, cc, tool = tool_chain(opt, tmp)
    _, ds = public_tree(tmp, opt.maya, env, True)
    project = ds.parent.parent
    source = ds / 'ds4_iq.cu'
    original = source.read_bytes()
    require(hashlib.sha256(original).hexdigest() == iq.FILES[source.name], 'unexpected IQ source')
    root = headers(tmp, opt.inputs, env)
    hip, _ = hip_flags(cc, root, iq.ARCH)
    print(tool(cc.name, '--version').splitlines()[0], file=sys.stderr)

    def apply(patch, *flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, patch],
               cwd=project, check=True, env=env)

    def compile_obj(label, *flags):
        obj = tmp / (label + '.o')
        print('Compiling ' + label, file=sys.stderr, flush=True)
        sp.run([*hip, *flags, '-cuid=maya_iq_probe', '--no-offload-new-driver', '-Xoffload-linker', '--threads=1',
                '-c', 'src/ds4/ds4_iq.cu', '-o', obj], env=env, cwd=project, check=True)
        return obj

    control = compile_obj('control')
    apply(PATCH)
    disabled = compile_obj('disabled')
    require(control.read_bytes() == disabled.read_bytes(), 'disabled object changed')
    print('PASS  disabled object identical', file=sys.stderr, flush=True)
    compile_obj('wave', FLAG)
    apply(iq.PATCH)
    both = source.read_bytes()
    compile_obj('both', FLAG, SHORT)
    apply(iq.PATCH, '-R')
    apply(PATCH, '-R')
    require(source.read_bytes() == original, 'unpatched IQ source not restored')
    apply(iq.PATCH)
    compile_obj('short', SHORT)
    apply(PATCH)
    require(source.read_bytes() == both, 'patch order changes IQ source')
    apply(PATCH, '-R')
    apply(iq.PATCH, '-R')
    require(source.read_bytes() == original, 'alternate reversal failed')
    print('PASS  both patch orders and reversal', file=sys.stderr, flush=True)


def selected(row):
    return (row['projection'] == 'gate_up' and row['format'] == 'IQ1_S' and int(row['persistent']) == 1
            and int(row['pair']) == int(row['ahead']) == 0 and int(row['rp']) == int(row['rw']) == 1)


def detail(tool, co, rows, wave):
    # Inspect the matching instructions again to distinguish table accesses,
    # wave shuffles and block barriers. Count sites in the linked image only.
    symbols = tool('llvm-nm', '-S', co)
    names = {s[-1]: name for name in re.findall(r'^\w+ \w+ T (\w+)$', symbols, re.M)
             if (s := iq.shape(name)) and s[:-1] == ('gate_up', 'IQ1_S', 1, 0, 1, 1, 0)}
    require(set(names) == {r['capacity'] for r in rows}, 'wave projection coverage')
    dis = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + ','.join(names.values()), co)
    parts = re.split(r'^[0-9a-f]+ <(\w+)>:\n', dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    for row in rows:
        n = row['capacity']
        body = asm[names[n]]
        reads = list(map(int, re.findall(r'^\s*v_readlane_b32\s+s\d+, v\d+, (\d+)\b', body, re.M)))
        require(sorted(reads) == (list(range(n)) if wave else []), 'unexpected lane reads')
        require(len(reads) == body.count('v_readlane_b32'), 'indirect lane read')
        counters = dict(barriers='s_barrier', ds_loads='ds_read', ds_stores='ds_write',
                        vector_loads='(?:flat|global)_load', vm_waits=r's_waitcnt.*vmcnt',
                        lgkm_waits=r's_waitcnt.*lgkmcnt')
        yield dict(mode='wave' if wave else 'block', capacity=n, code_bytes=row['code_bytes'],
                   vgpr=row['vgpr_count'], sgpr=row['sgpr_count'], lds_bytes=row['group_segment_fixed_size'],
                   private_bytes=row['private_segment_fixed_size'], spills=row['vgpr_spill_count'] + row['sgpr_spill_count'],
                   dots=row['dot4'], waits=row['waits'], readlane=len(reads),
                   **{k: len(re.findall(r'^\s*' + rx, body, re.M)) for k, rx in counters.items()},
                   normalized_sha256=row['normalized_sha256'])


def image(tool, co, short, *, expected=None):
    """Keep instructions, dispatch descriptors and metadata for every kernel."""
    data = co.read_bytes()
    sections = tool('llvm-readelf', '-WS', co)
    symbols = tool('llvm-nm', '-S', co)

    def spans(section, pattern):
        desc = re.search(r'\] \.' + section + r'\s+PROGBITS\s+(\w+) (\w+) (\w+)', sections)
        addr, start, size = (int(x, 16) for x in desc.groups())
        out = {}
        for loc, length, name in re.findall(pattern, symbols, re.M):
            pos, n = int(loc, 16) - addr, int(length, 16)
            require(name not in out and 0 <= pos < pos+n <= size, 'invalid device symbol')
            out[name] = (addr+pos, data[start+pos:start+pos+n])
        return out

    code = spans('text', r'^(\w+) (\w+) T (\w+)$')
    kd = spans('rodata', r'^(\w+) (\w+) R (\w+)\.kd$')
    notes = tool('llvm-readobj', '--notes', co).split('amdhsa.target:')[0]
    meta = {}
    for chunk in notes.split('  - .args:')[1:]:
        name = re.search(r'^    \.name:\s+(\w+)$', chunk, re.M)[1]
        require(name not in meta, 'duplicate metadata')
        meta[name] = chunk
    if expected is None:
        expected = 1475 if short else 1445
    require(len(code) == expected and code.keys() == kd.keys() == meta.keys(),
            'incomplete kernel inventory')
    return {name: (code[name], kd[name], meta[name]) for name in code}


def compare_images(tool, tmp, before, after, short):
    a, b = [image(tool, tmp / (label + '.co'), short) for label in (before, after)]
    require(a.keys() == b.keys(), 'different kernel inventory')
    targets = {name for name in a if (s := iq.shape(name)) and s[:-1] == ('gate_up', 'IQ1_S', 1, 0, 1, 1, 0)}
    require(len(targets) == (3 if short else 1), 'unexpected wave kernel coverage')
    for index, name in enumerate(('instructions', 'descriptor', 'metadata')):
        changed = {key for key in a if a[key][index] != b[key][index]}
        require(changed == targets, 'unexpected change in ' + name)
    print(f'PASS  {before} vs {after}, {len(a)-len(targets):,} other kernels byte-identical', file=sys.stderr)


def inspect_sets(tmp, opt):
    _, _, tool = tool_chain(opt, tmp)
    with iq.CSV.open() as f:
        baseline = list(csv.DictReader(f))
    singles, combined = [], []
    for label, wave, short in (('control', False, False), ('wave', True, False),
                               ('short', False, True), ('both', True, True)):
        obj = tmp / (label + '.o')
        all_rows = iq.inspect(tool, obj, short)
        unmodified = [r for r in all_rows if not wave or not selected(r)]
        expected = [r for r in baseline if (short or r['capacity'] == '4') and (not wave or not selected(r))]
        require([{k: str(v) for k, v in r.items()} for r in unmodified] == expected, label + ' other IQ kernels')
        probes = [r for r in all_rows if selected(r)]
        records = list(detail(tool, obj.with_suffix('.co'), probes, wave))
        (combined if short else singles).extend(records)
        print(f'PASS  {label} linked image, {len(unmodified)} matching controls', file=sys.stderr)
    compare_images(tool, tmp, 'control', 'wave', False)
    compare_images(tool, tmp, 'short', 'both', True)
    require(singles == [r for r in combined if r['capacity'] == 4], 'four-entry results depend on NE143')
    return sorted(combined, key=lambda r: (r['capacity'], r['mode']))


def validate(rows):
    require(len(rows) == 6, 'incomplete results')
    with iq.CSV.open() as f:
        base = {int(r['capacity']): r for r in csv.DictReader(f) if selected(r)}
    for index, n in enumerate((2, 3, 4)):
        left, right = rows[2*index:2*index+2]
        require([left['mode'], right['mode']] == ['block', 'wave'], 'mode order')
        require(left['normalized_sha256'] == base[n]['normalized_sha256'], 'control IQ code digest')
        require(left['normalized_sha256'] != right['normalized_sha256'], 'missing wave code')
        for r in (left, right):
            require(int(r['capacity']) == n and int(r['dots']) == 16*n, 'wrong entry count')
            require(int(r['private_bytes']) == int(r['spills']) == 0, 'scratch or spill')
            require(re.fullmatch('[a-f0-9]{64}', r['normalized_sha256']), 'digest')
        require(int(left['barriers']) == 2 and int(right['barriers']) == 1, 'barrier count')
        require(int(left['readlane']) == 0 and int(right['readlane']) == n, 'wave exchange sites')
        require(int(left['ds_loads']) == 8+2*n and int(right['ds_loads']) == 8, 'LDS reads')
        require(int(left['ds_stores']) == 3 and int(right['ds_stores']) == 1, 'LDS writes')
        require(int(left['lds_bytes']) > int(right['lds_bytes']) == 8192, 'table bytes')
        require(int(left['vector_loads']) == int(right['vector_loads']), 'vector load sites')
        require(int(left['vgpr']) > int(right['vgpr']) and int(left['sgpr']) < int(right['sgpr']), 'register tradeoff')
        require(int(left['waits']) > int(right['waits']), 'wait sites')
    print('PASS  three IQ1_S wave64 pairs with one codebook barrier and no spills', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--clang', default='clang++')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--fetch', action='store_true')
    parser.add_argument('--csv', action='store_true')
    opt = parser.parse_args()
    if not any((opt.maya, opt.inputs, opt.fetch, opt.csv)):
        with CSV.open() as f:
            validate(list(csv.DictReader(f)))
        return
    if not opt.maya or not (opt.inputs or opt.fetch):
        parser.error('specify --maya and either --inputs or --fetch')
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder).resolve()
        compile_sets(tmp, opt)
        rows = inspect_sets(tmp, opt)
        validate(rows)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if opt.csv:
        sys.stdout.write(out.getvalue())
    else:
        require(out.getvalue() == CSV.read_text(), 'compiler results differ from the reference')


if __name__ == '__main__':
    main()
