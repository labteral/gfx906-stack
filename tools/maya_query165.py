"""Reproduce the query layout address model and the complete IQ compiler comparison."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import DATA, require
from maya_q6_isa import FIELDS, pairs, read_asm, shape
from maya_row162 import WIDTHS, compare, emit, table

LAYOUTS = ('original', 'block158', 'row165')
REPORT = DATA / 'maya-row165.csv'
FOOTPRINT = DATA / 'maya-row165-loads.csv'


def offsets(base, kb, row_layout):
    block, lane = divmod(kb, 8)
    if row_layout:
        lead = -base % 64
        plane = base + lead
        return (plane + 16*kb, plane + 640 + 8*kb,
                base + 2*kb + (0 if 2*kb < lead else 960), base + 1040 + 2*block)
    b = base + 210*block
    plane = b + (b & 2)
    return (plane + 16*lane, plane + 128 + 8*lane, plane + 192 + 2*lane, b if b & 2 else b + 208)


def footprint():
    """Cover 64 consecutive rows starting on a 128-byte boundary."""
    # The 1050-byte stride cycles through all even row alignments modulo 128.
    for size in (32, 64, 128):
        for whole in (False, True):
            seen, touches = set(), [0]*4
            for wave in range(8):
                for block in (0, 4, 1, 2, 3):
                    step = [set() for _ in WIDTHS]
                    for lane in range(64):
                        row, ib = divmod(lane, 8)
                        base = (wave*8 + row)*1050
                        for i, (addr, width) in enumerate(zip(offsets(base, block*8+ib, whole), WIDTHS)):
                            require(base <= addr <= base+1050-width, 'read outside row')
                            if whole:
                                require(addr % width == 0, 'unaligned read')
                            for byte in range(addr, addr+width):
                                seen.add(byte)
                                step[i].add(byte // size)
                    for i, regions in enumerate(step):
                        touches[i] += len(regions)
            require(seen == set(range(64*1050)), 'incomplete weight coverage')
            yield dict(region_bytes=size, layout=LAYOUTS[1+whole], low=touches[0], high=touches[1],
                       scales=touches[2], factors=touches[3], total=sum(touches), distinct_bytes=len(seen))


def assembly(path, loops):
    """Check load widths and the compiler's loop annotations for the 8-lane decode family."""
    hist, seen, key = {}, Counter(), None
    with path.open() as f:
        for line in f:
            if line.startswith('_Z') and ':' in line:
                key = shape(line.partition(':')[0])
                if key and key[0] == 'lanes8' and key[-1] == 'packed':
                    hist[key] = Counter()
                else:
                    key = None
            if key:
                if 'Inner Loop Header:' in line:
                    seen[key] += 1
                if line.strip().startswith(('flat_load_', 'global_load_')):
                    hist[key][line.split()[0].split('_load_')[1]] += 1
                if line.startswith('; codeLenInByte'):
                    key = None
    require(len(hist) == 5, 'query kernel coverage')
    for key, counts in hist.items():
        # Four compiled steps, including the loop that the first phase executes twice.
        # Each step loads 4 fields, two activation vectors and one scale per column.
        # The final output may also read a bias value once per column.
        t = key[1]
        require(counts == Counter(dwordx4=4+8*t, dwordx2=4, ushort=8, dword=5*t), 'query load widths')
        require(seen[key] == loops, 'query loop count')
    return list(pairs(read_asm(path)))


def compile_isa(hip, project, env, tmp, label):
    path = tmp / (label + '.s')
    sp.run([*hip, '-DDS4_TEST_Q6140=1', '--offload-device-only', '-S', 'src/ds4/ds4_iq.cu', '-o', path],
           cwd=project, check=True, env=env)
    return assembly(path, 4 if label == 'block' else 1)


def audit():
    rows = table(REPORT)
    require(len(rows) == 102 and list(rows[0]) == FIELDS, 'incomplete compiler table')
    def pair(which):
        return [dict(r, variant='control' if j == 0 else 'packed')
                for i in range(0, len(rows), 3) for j in (0, which) for r in [rows[i+j]]]
    require(rows == list(compare(pair(1), pair(2), LAYOUTS)), 'unexpected query layout metrics')
    prev = table(DATA / 'maya-row162.csv')
    require([r for r in rows if r['variant'] != 'row165'] ==
            [r for r in prev if r['variant'] != 'row162'], 'different controls or block metrics')
    require(table(FOOTPRINT) == [{k:str(v) for k,v in r.items()} for r in footprint()], 'address counts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--assembly', type=Path, nargs=2, metavar=('BLOCK', 'ROW'))
    mode.add_argument('--loads', action='store_true')
    opt = parser.parse_args()
    if opt.loads:
        emit(list(footprint()))
    elif opt.assembly:
        emit(list(compare(assembly(opt.assembly[0], 4), assembly(opt.assembly[1], 1), LAYOUTS)))
    else:
        audit()
        print('PASS  query addresses, 102 compiler records and two independent sets of controls')
