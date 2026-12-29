"""Cross-compile the actual pull kernel with a minimal device-only HIP interface.

No host launch, HIP runtime, GPU access, weights or model pack. This probe
compares code generation within one compiler and does not predict bandwidth.
"""
import argparse
import csv
import hashlib
import re
import subprocess as sp
import sys
import tempfile
from pathlib import Path

from maya_anchor135 import HERE, DATA, blob, require

HEADER = 'src/ds4/ds4_pcie.cuh'
SHA = 'e2c1c5b6cc3eff6015499ef195c3ef20b5c0eb1ea6fb4b1de577ab4a8f0e44ce'
TARGET = 'gfx906:sramecc+:xnack-'
OUT = DATA / 'maya-fetch-isa.csv'
MODES = (('control', 0, 0), ('pair133', 133, 1), ('bound136', 136, 1), ('rolled136', 136, 2))


def metric(pattern, asm):
    value, = re.findall(pattern + r'\s*(\d+)', asm, flags=re.MULTILINE)
    return int(value)


def measure(asm):
    require(TARGET in asm and metric(r'^\s*\.wavefront_size:', asm) == 64, 'wrong target')
    values = {k: metric(r'^\s*\.'+k+':', asm) for k in (
        'vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count',
        'private_segment_fixed_size', 'group_segment_fixed_size')}
    values['code_bytes'] = metric(r'^; codeLenInByte =', asm)
    values['occupancy'] = metric(r'^; Occupancy:', asm)
    # Count static vector loads issued before a VM wait or vector store
    # within one basic block. Do not combine loads from different branches.
    peak = burst = loads = stores = 0
    for line in asm.splitlines():
        ins = line.split(';', 1)[0].strip()
        if ins.endswith(':') or ('waitcnt' in ins and 'vmcnt' in ins) or 'branch' in ins:
            burst = 0
        elif re.match(r'(?:flat|global)_load_dwordx4\b', ins):
            loads += 1
            burst += 1
            peak = max(peak, burst)
        elif re.match(r'(?:flat|global)_store_dwordx4\b', ins):
            stores += 1
            burst = 0
    require(loads and loads == stores, 'unexpected vector copy instructions')
    return dict(**values, load_sites=loads, peak_loads=peak)


def probe(repo, clang):
    header = blob(repo, HEADER)
    require(hashlib.sha256(header).hexdigest() == SHA, 'unexpected Maya PCIe header')
    version = sp.check_output([clang, '--version'], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / HEADER
        path.parent.mkdir(parents=True)
        path.write_bytes(header)
        for label, trial, mode in MODES:
            flags = []
            if trial:
                patch = HERE / f'maya-pair{trial}.patch'
                sp.run(['git', 'apply', '--no-index', '--whitespace=error', patch], cwd=tmp, check=True)
                flags = [f'-DDS4_TEST_PAIR{trial}={mode}']
            s = path.read_text()
            kernel = s[s.index('namespace maya::ds4::pcie'):s.index('inline void stream_fetch(')] + '}\n'
            for opt in ('-O2', '-O3'):
                cmd = [clang, opt, '-std=c++17', '-x', 'hip', '--offload-arch='+TARGET,
                       '--cuda-device-only', '-nogpuinc', '-nogpulib', '-nostdinc',
                       '-include', HERE/'maya_fetch_probe.hpp', *flags, '-S', '-', '-o', '-']
                asm = sp.check_output(cmd, cwd=tmp, input=kernel, text=True)
                yield dict(variant=label, opt=opt, compiler=version, **measure(asm))
            if trial:
                sp.run(['git', 'apply', '--no-index', '-R', patch], cwd=tmp, check=True)
                require(path.read_bytes() == header, 'patch reversal')


def check(data):
    require(len({r['compiler'] for r in data}) == 1, 'mixed compilers')
    require([(r['variant'],r['opt']) for r in data] ==
            [(name,opt) for name,_,_ in MODES for opt in ('-O2','-O3')], 'coverage')
    for row in data:
        for name in ('vgpr_count','sgpr_count','code_bytes','occupancy','load_sites'):
            require(int(row[name]) > 0, name)
        for name in ('vgpr_spill_count','sgpr_spill_count','private_segment_fixed_size'):
            require(int(row[name]) == 0, 'scratch or spill')
        require(int(row['group_segment_fixed_size']) == 704, 'shared memory')
        require(int(row['peak_loads']) == (1 if row['variant']=='control' else 2), 'load grouping')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path, help='local Git repository with the pinned Maya commit')
    parser.add_argument('--clang', default='clang++', help='Clang with the AMDGPU target')
    args = parser.parse_args()
    if args.maya:
        rows = list(probe(args.maya, args.clang))
    else:
        with OUT.open() as f:
            rows = list(csv.DictReader(f))
    check(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
