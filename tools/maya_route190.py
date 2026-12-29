#!/usr/bin/env python3
"""Exercise and inspect the optional gfx906 wave64 route publisher without hardware."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import blob
from maya_cache_replay import require
from maya_cpu_offline import TOOLS

PATCH = TOOLS / 'maya-route190.patch'
SOURCE = 'src/ds4/ds4_kernels.cu'
SWITCH = 'DS4_TEST_ROUTE190'
PREFIX = '__global__ void __launch_bounds__(512) route_publish_kernel('


def function(text, prefix):
    start = text.index(prefix)
    return text[start:re.compile(r'^}(?=;|$)', re.M).search(text, start).end()]


def simulate(tmp, maya, sanitize, dpp=False):
    src = tmp / SOURCE
    src.parent.mkdir(parents=True)
    before = blob(maya, SOURCE)
    src.write_bytes(before)
    apply = ['git', 'apply', '--no-index', '--whitespace=error-all']
    series = [PATCH, TOOLS/'maya-dpp195.patch'] if dpp else [PATCH]
    for path in series:
        sp.run([*apply, path], cwd=tmp, check=True)
    after = src.read_bytes()
    for path in reversed(series):
        sp.run([*apply, '-R', path], cwd=tmp, check=True)
    require(before != after and src.read_bytes() == before, 'failed to reverse the overlay')
    header = blob(maya, SOURCE + 'h').decode()
    request = [re.search(r'^constexpr int ' + name + r' = [^;]+;', header, re.M)[0]
               for name in ('kWin', 'kPicks', 'kMaxDim', 'kAhead1')]
    request.append(function(header, 'struct Req {')+';')
    (tmp/'request.inc').write_text('\n'.join(request)+'\n')
    cxx = shlex.split(os.environ.get('CXX', 'clang++'))
    start = '__device__ __forceinline__ unsigned route_keep('

    def fragment(code, flags):
        code = code.decode()
        require('pdl_launch(route_publish_kernel, T, 512, 0, s,' in code, 'unexpected launch')
        source = function(code, start) + '\n' + function(code, PREFIX)
        return sp.check_output([*cxx, '-std=c++20', '-E', '-P', '-x', 'c++', *flags, '-'],
                               input=source, cwd=tmp, text=True).strip()

    name = 'DS4_TEST_DPP195' if dpp else SWITCH
    hip, gpu, switch = '-DMAYA_USE_HIP=1', '-D__gfx906__=1', '-D'+name+'=1'
    baseline = fragment(before, [hip, gpu])
    for flags in ([hip, gpu], [hip, gpu, '-D'+name+'=0'], [hip, switch], [gpu, switch]):
        require(fragment(after, flags) == baseline, 'disabled kernel source changed')
    trial = fragment(after, [hip, gpu, switch])
    require(trial.count('__builtin_amdgcn_mov_dpp') == (8 if dpp else 0), 'DPP activation')
    marker = 'if (threadIdx.x < 64) {'
    require(marker not in baseline and trial.count(marker) == 1, 'wrong active path')
    for filename, code in [('control', baseline), ('trial', trial)]:
        code = code.replace(marker, marker+' ++active;')
        code = code.replace(PREFIX, 'Lane route_publish_kernel(')
        require(code.count('Lane route_publish_kernel(') == 1, 'kernel extraction')
        (tmp/(filename + '.inc')).write_text(code+'\n')
    options = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    if dpp:
        options.extend(['-include', TOOLS/'gfx906_dpp195.hpp'])
    sp.run([*cxx, '-std=c++20', '-O2', '-ffp-contract=off', '-fno-strict-aliasing', '-I.', *options,
            TOOLS/'maya_route190.cpp', '-o', 'check'], cwd=tmp, check=True)
    print('PASS  pinned source, reversal and four compile guard controls', flush=True)
    sp.run([tmp/'check'], cwd=tmp, check=True)


def relocated(tool, co, name, size, descriptors=202, table_bytes=64):
    """Match PC-relative users by instruction bytes and exact target."""
    raw = co.read_bytes()
    secs = tool('llvm-readelf', '-WS', co)
    syms = tool('llvm-nm', '-S', co)

    def section(label):
        addr, start, n = (int(x, 16) for x in re.search(
            r'\] \.' + label + r'\s+PROGBITS\s+(\w+) (\w+) (\w+)', secs).groups())
        return addr, raw[start:start+n]

    addr, code = section('text')
    ro, data = section('rodata')
    loc = int(re.search(r'^(\w+) \w+ T ' + re.escape(name) + '$', syms, re.M)[1], 16)
    body = bytearray(code[loc-addr:loc-addr+size])
    asm = tool('llvm-objdump', '-d', '--disassemble-symbols='+name, co)
    entries = re.findall(r'^\s*s_getpc_b64\s+s\[(\d+):\d+\]\s+// [\dA-Fa-f]+: [\dA-Fa-f]+\n'
                         r'\s*s_add_u32 s\1, s\1, 0x([a-f0-9]+)\s+// ([\dA-Fa-f]+):', asm, re.M)
    require(len(entries) == asm.count('s_getpc_b64') > 0, 'unrecognized address computation')
    refs = []
    for _, literal, pc in entries:
        pc, delta = int(pc, 16), int(literal, 16)
        dest, pos = (pc + delta) % 2**32, pc+4-loc
        require(0 < pos < len(body)-4 and body[pos:pos+4] == delta.to_bytes(4, 'little'),
                'unexpected relocation')
        if 'widen_rows_f16_kernel' in name:
            flag = int(re.search(r'^(\w+) 0*8 B _ZN4maya3ds411g_widen_badE$', syms, re.M)[1], 16)
            require(dest == flag, 'widen flag target')
            refs.append((pos, 'g_widen_bad'))
        else:
            # Compare the same offset inside the table after the descriptors.
            index = dest-ro-descriptors*64
            require(len(data) == descriptors*64+table_bytes and 0 <= index < table_bytes, 'table target')
            refs.append((pos, index, data[-table_bytes:]))
        body[pos:pos+4] = bytes(4)
    return bytes(body), refs


def verify_images(root, cc, env, original, candidate, left, right, mode='route190'):
    from maya_ack177 import fetch_records

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)

    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    paths = [root / (p.name + '.route.co') for p in (original, candidate)]
    require(len(left) == 33 and pairs == [tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)],
            'changed a device image outside ds4_kernels.cu')
    a, b = [fetch_records(tool, path) for path in paths]
    if mode == 'dual203':
        from maya_dual203 import verify_dual
        b = verify_dual(tool, paths, a, b)
        verify_others(tool, paths, a, b, set(), extra=1)
        return
    if mode in ('shape200', 'hot202'):
        from maya_shape200 import verify_shape
        b = verify_shape(tool, paths, a, b, hot=mode=='hot202')
        verify_others(tool, paths, a, b, set(), extra=1)
        return
    require(len(a) == 202 and a.keys() == b.keys(), 'unexpected symbol inventory')
    if mode == 'attn199':
        from maya_attn199 import verify_loops
        changed = verify_loops(tool, paths, a, b)
    else:
        changed = verify_publishers(tool, paths, a, b, mode)
    verify_others(tool, paths, a, b, changed)


def verify_publishers(tool, paths, a, b, mode):
    require(mode in ('route190', 'finite191', 'dpp195'), 'unknown routing variant')
    labels = ['route_publish_kernel']
    if mode == 'finite191':
        labels.extend(['route_kernel', 'route_ahead_kernel', 'route_pair_kernel'])
    changed = set()
    for label in labels:
        key, = [name for name in a if label in name]
        changed.add(key)
        require(a[key]['sha256'] != b[key]['sha256'], 'missing activation')
        for field in ('group_segment_fixed_size', 'kernarg_segment_size', 'private_segment_fixed_size',
                      'vgpr_spill_count', 'sgpr_spill_count'):
            require(a[key][field] == b[key][field], 'router resource or ABI drift')
        require(not any(b[key][field] for field in ('private_segment_fixed_size', 'vgpr_spill_count',
                                                    'sgpr_spill_count')), 'router spills')
    key, = [name for name in changed if 'route_publish_kernel' in name]
    for records, path in zip((a, b), paths):
        r = records[key]
        require(r['group_segment_fixed_size'] == 8644 and
                r['kernarg_segment_size'] == 392 and
                r['private_segment_fixed_size'] == r['vgpr_spill_count'] == r['sgpr_spill_count'] == 0,
                'unexpected publisher workspace or ABI')
        asm = tool('llvm-objdump', '-d', '--disassemble-symbols='+key, path)
        require(asm.count('ds_read2st64_b32') == (3 if mode in ('route190','dpp195') and records is b else 0),
                'check paired wave reads')
        if mode in ('route190', 'dpp195'):
            from gfx906_dpp195 import verify_maya
            verify_maya(tool, path, key, r, 'block' if records is a else mode)
        print(path.name, r, file=sys.stderr)
    return changed


def verify_others(tool, paths, a, b, changed, extra=0):
    moved = 0
    for name in a:
        if name in changed or a[name] == b[name]:
            continue
        require(any(tag in name for tag in ('widen_rows_f16_kernel', 'engram_dequant_', 'index_score_sdot4'))
                and dict(a[name], sha256='') == dict(b[name], sha256=''), 'check other kernel ' + name)
        x, y = [relocated(tool, path, name, a[name]['text_bytes'], len(a)+i*extra)
                for i,path in enumerate(paths)]
        require(x == y, 'other instructions or targets changed')
        moved += len(x[1])
    print(f'PASS  32 exact images, {len(a)-len(changed)} other kernels match after {moved} verified PC displacements',
          file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--dpp', action='store_true', help='apply the gfx906 DPP overlay after route190')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        simulate(Path(td).resolve(), args.maya.resolve(), args.sanitize, args.dpp)


if __name__ == '__main__':
    main()
