#!/usr/bin/env python3
"""Compare the block and row Q6_K layouts on synthetic output projections, without a GPU."""
import argparse
import csv
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, DATA, require
from maya_cpu_offline import public_tree
from maya_hip_build import build_env, headers, hip_flags
from maya_ne143 import ARCH
from maya_q6 import function, part, slices
from maya_q6_isa import FIELDS, check, pairs, read_asm, shape
import maya_scope158 as scope

PATCH = HERE / 'maya-row162.patch'
REPORT = DATA / 'maya-row162.csv'
FOOTPRINT = DATA / 'maya-row162-loads.csv'
WIDTHS = (16, 8, 2, 2)
FAMILIES = ('original', 'block158', 'row162')


def offsets(row, kb, whole):
    base = row * 6720
    if whole:
        return (base+16*kb, base+4096+8*kb, base+6144+2*kb, base+6656+2*(kb//8))
    block = base + 210*(kb//8)
    lane = kb % 8
    plane = block + (block & 2)
    return (plane+16*lane, plane+128+8*lane, plane+192+2*lane, block if block & 2 else block+208)


def footprint():
    """2 adjacent rows, 8 iterations of a 64-lane wave. Sum distinct regions per load and step."""
    for size in (32, 64, 128):
        for whole in (False, True):
            seen, touches = set(), [0]*4
            for first in range(0, 256, 32):
                step = [set() for _ in WIDTHS]
                for lane in range(64):
                    row, col = divmod(lane, 32)
                    for index, (addr, width) in enumerate(zip(offsets(row, first+col, whole), WIDTHS)):
                        require(row*6720 <= addr <= (row+1)*6720-width, 'out of row')
                        for byte in range(addr, addr+width):
                            seen.add(byte)
                            step[index].add(byte//size)
                for i, chunks in enumerate(step):
                    touches[i] += len(chunks)
            require(seen == set(range(13440)), 'incomplete rows')
            yield dict(region_bytes=size, layout=FAMILIES[1+whole], low=touches[0], high=touches[1],
                       scales=touches[2], factors=touches[3], total=sum(touches), distinct_bytes=len(seen))


def compare(block, row, labels=FAMILIES):
    for table in (block, row):
        check(table)
    require(block[::2] == row[::2], 'unmodified kernel metrics changed')
    for orig, a, b in zip(block[::2], block[1::2], row[1::2], strict=True):
        require(a['loads'] == b['loads'] and a['dot4'] == b['dot4'], 'changed load or dot count')
        for field in ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size'):
            require(int(b[field]) <= int(a[field]), 'additional spills or private memory')
        for label, item in zip(labels, (orig, a, b), strict=True):
            yield dict(item, variant=label)


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def emit(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def audit():
    rows = table(REPORT)
    require(len(rows) == 102 and list(rows[0]) == FIELDS, 'incomplete compiler table')
    def pair(which):
        return [dict(r, variant='control' if j == 0 else 'packed')
                for i in range(0, len(rows), 3) for j in (0, which) for r in [rows[i+j]]]
    require(rows == list(compare(pair(1), pair(2))), 'unexpected layout order or metrics')
    require(table(FOOTPRINT) == [{k:str(v) for k, v in r.items()} for r in footprint()], 'address counts')


def assembly(path):
    # Check that the four modeled fields have four matching memory instructions at each likely width.
    seen, key = {}, None
    with path.open() as f:
        for line in f:
            if line.startswith('_Z') and ':' in line:
                key = shape(line.partition(':')[0])
                if key and key[0] == 'rows1_hold' and key[-1] == 'packed':
                    seen[key] = []
                else:
                    key = None
            if key and line.strip().startswith(('flat_load_', 'global_load_')):
                seen[key].append(line.split()[0].split('_load_')[1])
    # The single-column kernel interleaves activation and weight reads.
    # Include two activation vectors, one scale and a possible bias read per column.
    fields = ['dwordx2', 'dwordx4', 'ushort', 'ushort']
    column = ['dwordx4', 'dwordx4', 'dword', 'dword']
    require(len(seen) == 5 and all(sorted(v) == sorted(fields + column * k[1])
                                  for k, v in seen.items()), 'unexpected load widths')
    return list(pairs(read_asm(path)))


def cpu(tmp, ds, base, env, sanitize):
    host, src, header, ref = [(ds/f).read_text() for f in ('ds4_model.cu','ds4_iq.cu','ds4_iq.cuh','ds4_q6k.cuh')]
    def packer(text):
        return part(text, '    static void pack_q6_140(', '#endif')
    harness = packer(host) + function(ref, 'inline float q5k_f16_host(') + function(ref, 'inline void q6k_values(')
    (tmp/'reference.inc').write_text(harness)
    (tmp/'kernels.inc').write_text(slices(src, header))
    (tmp/'guard.inc').write_text(function(src, 'static bool row162_ok('))
    require(src.count('!row162_ok(') == 3 and 'if (b.type == kQ6Packed140) return false;' in src,
            'incomplete row guards')
    flags = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20', '-O2', '-Werror=format',
             '-fno-fast-math', '-ffp-contract=off']
    # Share the original upload tests. Only the packer and its comment precede mat_bf16 differently.
    comment = '    // Input is a private host staging buffer.'
    before = base.replace(part(base, comment, '#endif'), part(host, '    // Row162 packs', '#endif'))
    scope.fixture(tmp, ds, before, host, flags, env)
    if sanitize:
        flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    def build(src, name, extra=()):
        exe = tmp/name
        sp.run([*flags, *extra, '-I', tmp, HERE/src, '-o', exe], cwd=tmp, env=env, check=True)
        return exe
    sp.run([build('maya_row162.cpp', 'cpu')], env=env, cwd=tmp, check=True)
    exe = build('maya_scope158.cpp', 'upload', ['-DTEST_ROW162=1'])
    cases = [(v, 'wo_b_row162') for v in (None, '', '0', '01', '11', '1 ', 'true', '1')]
    cases += [('1', v) for v in (None, '', 'all', 'wo_b', 'wq_b', 'wo_b_row162 ', 'WO_B_ROW162')]
    attempts = 0
    for value, role in cases:
        settings = {k:v for k, v in ((scope.FLAG,value), (scope.SCOPE,role)) if v is not None}
        want = 'wo_b' if value == '1' and role == 'wo_b_row162' else 'off'
        proc = sp.run([exe, want], cwd=tmp, env={**env, **settings}, capture_output=True)
        if proc.returncode:
            sys.stderr.buffer.write(proc.stderr)
            raise ValueError('upload fixture failed')
        lines = proc.stderr.splitlines(keepends=True)
        scope.coverage(lines, want, 'row162')
        require(int(proc.stdout) == (196 if want == 'wo_b' else 80), 'unexpected test count')
        attempts += int(proc.stdout)
        if want == 'wo_b':
            for bad in (lines[:-1], lines+lines[:1], [lines[0].replace(b'row162', b'scope158')]+lines[1:]):
                try:
                    scope.coverage(bad, want, 'row162')
                except ValueError:
                    continue
                raise ValueError('accepted incorrect row coverage')
    print(f'PASS  {attempts} upload attempts, 40 matched matrices and 63 misaligned cases rejected', file=sys.stderr)


def run(opt, tmp):
    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent))
    model, ds = public_tree(tmp, opt.maya, env, True)
    project = ds.parent.parent
    files = (model, ds/'ds4_iq.cu', ds/'ds4_iq.cuh')
    clean = [f.read_bytes() for f in files]
    def apply(path, *flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error-all', *flags, path],
               cwd=project, check=True, env=env)
    apply(scope.Q6)
    base = model.read_text()
    apply(scope.PATCH)
    if opt.inputs:
        hip, _ = hip_flags(opt.clang, headers(tmp, opt.inputs, env), ARCH)
        def compile_one(label):
            path = tmp/(label+'.s')
            sp.run([*hip, '-DDS4_TEST_Q6140=1', '--offload-device-only', '-S', 'src/ds4/ds4_iq.cu', '-o', path],
                   cwd=project, check=True, env=env)
            return assembly(path)
        first = compile_one('block')
    apply(PATCH)
    cpu(tmp, ds, base, env, opt.sanitize)
    if opt.inputs:
        for switch in ('0','1'):
            sp.run([*hip, '-DDS4_TEST_Q6140='+switch, '-fsyntax-only', 'src/ds4/ds4_model.cu', 'src/ds4/ds4_iq.cu'],
                   cwd=project, check=True, env=env)
        rows = list(compare(first, compile_one('row')))
        require(table(REPORT) == [{k:str(v) for k, v in r.items()} for r in rows], 'different compiler metrics')
        print('PASS  matching controls and 102 gfx906 compiler records', file=sys.stderr)
    for path in (PATCH, scope.PATCH, scope.Q6):
        apply(path, '-R')
    require(clean == [f.read_bytes() for f in files], 'row overlay reversal')
    print('PASS  exact reversal of all three overlays', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--maya', type=Path)
    mode.add_argument('--log', type=Path)
    mode.add_argument('--loads', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--mode', choices=('off', 'active'))
    opt = parser.parse_args()
    if (opt.inputs or opt.sanitize) and not opt.maya or bool(opt.log) != bool(opt.mode):
        parser.error('use --maya with build options, or --log FILE --mode off|active')
    if opt.log:
        try:
            with opt.log.open('rb') as f:
                scope.coverage(f, 'wo_b' if opt.mode == 'active' else 'off', 'row162')
        except OSError:
            parser.error('cannot read process log')
        except ValueError as exc:
            parser.error(str(exc))
        print('PASS  row162 coverage', opt.mode)
    elif opt.loads:
        emit(list(footprint()))
    else:
        audit()
        if opt.maya:
            with tempfile.TemporaryDirectory(prefix='row162-') as name:
                run(opt, Path(name).resolve())
        else:
            print('PASS  Q6_K row layout, compiler and address counts')


if __name__ == '__main__':
    main()
