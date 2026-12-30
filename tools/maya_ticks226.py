#!/usr/bin/env python3
"""Check a serial DeepSeek fetch observer or summarize a complete timed session."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from typing import NamedTuple

sys.dont_write_bytecode = True
from maya_ack177 import kernel
from maya_cpu_offline import TOOLS, public_tree, slice_code
from maya_hip_build import build_env
from maya_prepare import TRIALS, inventory, overlay, patch
from maya_sample150 import STAGES, Sample, parse as samples, require

FETCH = STAGES.index('fetch')
WAIT = STAGES.index('wait')
ORDER = ('sample150g',) * 3 + ('ticks226',) * 3


class Timed(NamedTuple):
    row: Sample
    khz: int
    publication: int
    readiness: int


def parse(lines):
    gpu, ticks, end = [], [], False
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith(('sample150', 'ticks226')):
            continue
        require(not end, 'second session or data after footer')
        key = fields[0]
        if key == 'sample150_end':
            end = True
            gpu.append(line)
            continue
        require(key == ORDER[(len(gpu) + len(ticks)) % 6], 'missing or misplaced clock record')
        if key == 'sample150g':
            gpu.append(line)
        else:
            require(len(fields) == 6 and all(re.fullmatch('[0-9]{1,20}', v) for v in fields[1:]),
                    'invalid clock record')
            ticks.append(tuple(map(int, fields[1:])))
    rows = samples(gpu)
    require(len(ticks) == len(rows) and len({t[2] for t in ticks}) == 1, 'incomplete clocks or changed frequency')
    result = []
    for r, (window, layer, khz, first, flags) in zip(rows, ticks, strict=True):
        require((r.window, r.layer) == (window, layer), 'clock sequence mismatch')
        require(0 < khz <= 0x7fffffff and 0 < first < 0xffffffff and 0 <= flags < 0xffffffff, 'clock range')
        require(bool(flags) == bool(r.pulls), 'poll count disagrees with pulls')
        require(not r.pulls or r.payload // r.pulls in (6912000, 7649280), 'wrong XS expert size')
        # sample150 prints milliseconds to six decimals. Only allow half a printed unit for rounding.
        require(first + flags <= (r.ms[FETCH] + 0.0000005) * khz, 'polls exceed the fetch interval')
        result.append(Timed(r, khz, first, flags))
    return result


def report(rows, group, stream):
    batches = defaultdict(list)
    for t in rows:
        r = t.row
        key = (r.path, r.width, r.layer if group == 'layer' else -1, r.pulls)
        batches[key].append(t)
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(('path', 'width', 'layer', 'pulls_per_visit', 'visits', 'khz', 'total_bytes',
                  'fetch_us', 'publish_poll_us', 'ready_poll_us', 'remainder_us', 'cpu_wait_us'))
    for key, batch in sorted(batches.items()):
        khz = batch[0].khz
        avg = 1000 / len(batch)
        fetch = sum(t.row.ms[FETCH] for t in batch) * avg
        wait = sum(t.row.ms[WAIT] for t in batch) * avg
        front = sum(t.publication for t in batch) * avg / khz
        ready = sum(t.readiness for t in batch) * avg / khz
        rest = max(0., fetch - front - ready)
        out.writerow((*key, len(batch), khz, sum(t.row.payload for t in batch),
                      *(f'{x:.6f}' for x in (fetch, front, ready, rest, wait))))


def check_clock_sites(body):
    sites = list(re.finditer(r'^\s*s_memrealtime\s+', body, re.M))
    require(len(sites) == 8, 'expected four timer pairs')
    for j, offset in enumerate(('', 'offset:144 ', 'offset:148 ', 'offset:152 ')):
        part = body[sites[2*j].end():sites[2*j+1].start()]
        loads = re.findall(r'^\s*flat_load_dword\s+([^\n]+)$', part, re.M)
        require(len(loads) == 1 and loads[0].endswith(' ' + offset + 'glc') and
                ('offset:' in loads[0]) == bool(offset), 'wrong clocked load')
        at = part.index(loads[0])
        wait = part.find('s_waitcnt vmcnt(0)', at)
        branch = part.find('s_cbranch_execnz', at)
        require(at < wait < branch, 'load completion and loop must precede the stop timestamp')


def audit(root, maya, inputs, clang):
    from maya_fetch_hip import analyze
    from maya_fetch_isa import TARGET
    from maya_hip_build import headers, hip_flags
    env = build_env(root)
    cc = Path(shutil.which(clang) or clang).absolute()
    hip, _ = hip_flags(cc, headers(root, inputs, env), TARGET)
    public_tree(root, maya, env, True)
    patch(root, 'maya-rounds142.patch')

    def build(label, *flags):
        asm, obj = root / (label + '.s'), root / (label + '.o')
        sp.run([*hip, *flags, '-cuid=maya_linux_1', '--offload-device-only', '-S', 'src/ds4/ds4_model.cu',
                '-o', asm], cwd=root / 'maya', env=env, check=True)
        sp.run([cc.with_name('llvm-mc'), '-triple=amdgcn-amd-amdhsa', '-mcpu=gfx906', '-mattr=+sramecc,-xnack',
                '-filetype=obj', asm, '-o', obj], env=env, check=True)
        require(not sp.check_output([cc.with_name('llvm-nm'), '--undefined-only', obj], env=env).strip(),
                'unresolved model device symbol')
        src = asm.read_text()
        entry, = re.findall(r'^(_Z\w+stream_fetch_kernel\w+):', src, re.M)
        body = slice_code(src, entry + ':', '; -- Begin function')
        if label == 'ticks226':
            check_clock_sites(body)
        else:
            require('s_memrealtime' not in body, 'unexpected clock in control')
        record = analyze(asm)
        require(record['group_segment_fixed_size'] == 704 and
                not any(record[k] for k in ('private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count')),
                'unexpected scratch usage')
        print(label, record, file=sys.stderr)
        return obj.read_bytes()

    ref = build('control')
    overlay(root, TRIALS['ticks226'])
    require(ref == build('disabled'), 'gate changed the control device object')
    require(ref != build('ticks226', '-DDS4_TEST_SAMPLE150=1'), 'missing clock changes')
    overlay(root, TRIALS['ticks226'], reverse=True)
    require(ref == build('restored'), 'device rollback mismatch')
    print('PASS  four gfx906 clock pairs, control and rollback byte-identical')


def replay(root, maya, sanitize):
    env = build_env(root)
    path, headers = public_tree(root, maya, env, False)
    patch(root, 'maya-rounds142.patch')
    pcie = headers / 'ds4_pcie.cuh'
    old = pcie.read_text()
    before = inventory(root / 'maya')
    overlay(root, TRIALS['ticks226'])
    new, model = pcie.read_text(), path.read_text()
    overlay(root, TRIALS['ticks226'], reverse=True)
    require(inventory(root / 'maya') == before, 'failed reversal')
    layout = slice_code(old, 'constexpr int kPullEnt', '// the device\'s clock in ns')
    require(layout in new and layout.count('unsigned pad[2];') == 1, 'pull layout changed')
    require(new.count('wall_clock64()') == old.count('wall_clock64()') + 4, 'timer sites')
    require(model.count('pcie::fetch226(') == 2 and model.count('if (obs && !LD.direct)') == 2 and
            'P->pad[0] = P->pad[1] = 0u;' in model and
            'CK(cudaStreamSynchronize(d.st));' in model[model.index('collect226();')-225:model.index('collect226();')],
            'clock lifetime')
    require('pcie::stream_fetch(ln_cal_pull, seq' in model and
            'token ? plan : nil, token ? plan2 : nil, token ? k : kSlots, token ? nil : plan, token ? 0 : width * 8' in new,
            'fetch arguments')
    begin = new.index('#if DS4_TEST_SAMPLE150 == 1\n// Separate entry')
    end = new.index('inline void stream_fetch(', begin)
    active = kernel(new[:begin] + new[end:])
    (root / 'layout.inc').write_text(layout)
    (root / 'base.inc').write_text(kernel(old))
    (root / 'kernel.inc').write_text(active)
    (root / 'launch.inc').write_text(slice_code(new, 'inline void fetch226(', '\n#endif'))
    (root / 'collect.inc').write_text(slice_code(model, '    int ticks226_khz =', '\n    }\n#endif') + '\n    }\n')
    flags = ['-O2']
    if sanitize:
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = root / 'check'
    sp.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, '-I', root,
            TOOLS / 'maya_ticks226.cpp', '-o', exe], cwd=root, env=env, check=True)
    p = sp.run([exe], cwd=root, env=env, text=True, stderr=sp.PIPE)
    require(p.returncode == 0, 'clock fixture failed\n' + p.stderr[-2000:])
    expected = [f'ticks226 {window} {layer + index} 25000 37 {111*j}' for index, window in enumerate((1, 9))
                for j, layer in enumerate((0, 13, 27))]
    require(p.stderr.splitlines() == expected, 'clock output mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya', type=Path)
    source.add_argument('--log', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path, help='also audit the device assembly using pinned HIP inputs')
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--group', choices=('layer', 'width'), default='width')
    opt = parser.parse_args()
    if opt.maya:
        with tempfile.TemporaryDirectory(prefix='maya-ticks-') as name:
            replay(Path(name).resolve(), opt.maya.resolve(), opt.sanitize)
        if opt.inputs:
            with tempfile.TemporaryDirectory(prefix='maya-clocks-') as name:
                audit(Path(name).resolve(), opt.maya.resolve(), opt.inputs.resolve(), opt.clang)
    else:
        if opt.sanitize or opt.inputs:
            parser.error('--sanitize and --inputs require --maya')
        with opt.log.open(errors='replace') as stream:
            report(parse(stream), opt.group, sys.stdout)
