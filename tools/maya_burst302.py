#!/usr/bin/env python3
"""Check the Maya-XS mapped copy on the host or cross-assemble it without a GPU."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_fetch_hip import HERE, HEADER, SHA, blob, fetch_compiler, fetch_entry, require, slice_code
from maya_flags178 import poll_events
from maya_prepare import TRIALS, overlay, patch

DATA = HERE.parent / 'docs/data'
TRIAL = TRIALS['burst302']


def schedule(matrix_bytes):
    """Return original and new load group widths for each wave of the 60-block grid."""
    require(matrix_bytes in (2304000, 3041280), 'unknown matrix')
    columns, extra = divmod(matrix_bytes // 1024, 240)
    require(columns % 3 == 0 and extra == 90, 'shape changed')
    for wave in range(240):
        first = 5 + int(wave < extra)
        yield (3,) * (columns // 3) + (1,) * (wave < extra), (first, columns - 5)


def host(tmp, opt):
    original = blob(opt.maya, HEADER)
    require(hashlib.sha256(original).hexdigest() == SHA, 'unexpected PCIe header')
    path = tmp / 'maya' / HEADER
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    overlay(tmp, TRIAL)
    text = path.read_text()
    helper = slice_code(text, 'template <int N, class Global>', '#endif')
    constraint = 'asm("" : "+v"(a), "+v"(b));'
    require(helper.count(constraint) == 1, 'expected a register constraint')
    # Substitute a coverage hook for the empty AMDGPU register constraint.
    (tmp / 'burst302.inc').write_text(helper.replace('__device__ __forceinline__', 'inline').replace(
        constraint, 'record(N, at);'))
    loop = slice_code(text, '            using Vec141', '#else')
    require(loop.count('burst302<') == 4 and 'out[j + 2 * step] = c;' in loop, 'two bursts and fallback')
    overlay(tmp, TRIAL, reverse=True)
    require(path.read_bytes() == original, 'header reversal')
    source = (HERE / 'maya_fetch_host.cpp').read_text()
    require(source.count('/* COPY */') == 1, 'host harness marker')
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if opt.sanitize else []
    exe = tmp / 'copy'
    sp.run([opt.clang, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', *flags,
            '-D__gfx906__=1', '-D__HIP_PLATFORM_AMD__=1', '-DBURST302_HOST=1',
            *TRIAL.flags('trial', 'HIP'), '-x', 'c++', '-', '-o', exe], cwd=tmp,
           input=source.replace('/* COPY */', loop), text=True, check=True)
    sp.run([exe], cwd=tmp, check=True)


def groups(body):
    """Match load and store offsets and each VM wait in a single basic block."""
    widths, reads, stores, waits = [], [], [], []
    for line in body.splitlines():
        ins = line.partition(';')[0].strip()
        match = re.match(r'global_(load|store)_dwordx4\b', ins)
        if match:
            delta = re.search(r'\boffset:(-?\d+)', ins)
            offset = int(delta[1]) if delta else 0
            if match[1] == 'load':
                require(not waits and not stores, 'load after a wait or store in the same group')
                reads.append(offset)
            else:
                require(reads and len(waits) == len(stores) + 1, 'expected wait before each store')
                stores.append(offset)
                n = len(reads)
                if len(stores) == n:
                    expected = [1024 * (i - n // 2) for i in range(n)] if n >= 4 else [0] * n
                    require(reads == stores == expected and waits == [n - 1] * n, 'offsets or VM waits')
                    widths.append(n)
                    reads, stores, waits = [], [], []
        elif reads:
            require(not ins.endswith(':') and 'branch' not in ins, 'split group')
            wait = re.search(r'\bvmcnt\((\d+)\)', ins)
            if wait:
                waits.append(int(wait[1]))
    require(not reads and widths, 'incomplete or absent vector copy')
    return sorted(widths)


def analyze(path):
    row, body, op = fetch_entry(path)
    require(op == 'global', 'copy left global address space')
    widths = groups(body)
    require(sorted(poll_events(body)) == sorted([('flat', 0), ('flat', 0), ('global', 4),
                                                  ('global', 200), ('flat', 144), ('flat', 400)]),
            'poll sites changed')
    return dict(**row, groups='/'.join(map(str, widths)), barriers=body.count('s_barrier'),
                invalidations=body.count('buffer_wbinvl1_vol'))


def cross(tmp, opt):
    build = fetch_compiler(tmp, opt.maya, opt.inputs, opt.clang, analyzer=analyze)
    path = tmp / 'maya' / HEADER
    original = path.read_bytes()
    require(hashlib.sha256(original).hexdigest() == SHA, 'unexpected PCIe header')
    overlay(tmp, TRIALS['triple178'])
    control = build('triple178', *TRIAL.flags('control', 'HIP'))
    patch(tmp, TRIAL.patch)
    require(control == build('disabled', *TRIAL.flags('control', 'HIP')), 'disabled device object changed')
    build('burst302', *TRIAL.flags('trial', 'HIP'))
    overlay(tmp, TRIAL, reverse=True)
    require(path.read_bytes() == original, 'cross-build reversal')
    return [dict(arm=name, **analyze(tmp / (name + '.s'))) for name in ('triple178', 'burst302')]


def check(rows):
    require([r['arm'] for r in rows] == ['triple178', 'burst302'], 'expected matched controls')
    for row, widths in zip(rows, ([1, 3], [1, 3, 4, 5, 6, 7]), strict=True):
        require(row['groups'] == '/'.join(map(str, widths)) and int(row['peak_loads']) == max(widths)
                and int(row['load_sites']) == sum(widths), 'static load groups')
        require(all(int(row[key]) == 0 for key in ('private_segment_fixed_size', 'vgpr_spill_count',
                                                  'sgpr_spill_count')), 'spills or scratch')
        require(int(row['group_segment_fixed_size']) == 704 and int(row['barriers']) == 4 and
                int(row['invalidations']) == 8, 'shared memory, barriers or invalidations')
        require(all(int(row[key]) > 0 for key in ('vgpr_count', 'sgpr_count', 'code_bytes', 'occupancy')),
                'missing resource counts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true')
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--host', action='store_true')
    src.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    require(not args.sanitize or args.host, '--sanitize requires --host')
    if not any((args.host, args.inputs, args.maya)):
        with (DATA / 'maya-burst302.csv').open() as f:
            check(list(csv.DictReader(f)))
        print('PASS  mapped expert copy groups and HIP resources')
        return
    require(args.maya and (args.host or args.inputs), 'provide --maya with --host or --inputs')
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        if args.host:
            host(tmp, args)
            return
        rows = cross(tmp, args)
    check(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
