"""Verify the opt-in resident/arriving expert split on the pinned public DS4 tree."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

import maya_live152 as live
from maya_ack177 import fetch_records
from maya_cpu_offline import TOOLS, public_tree, slice_code
from maya_linux import build_env
from maya_q6 import function, part
from maya_cache_replay import require

PATCH = TOOLS/'maya-resident209.patch'
FLAG = 'DS4_TEST_RESIDENT209'
TAG = re.compile(r'ds4: resident209 end on=([01]) visits=(\d+) eligible=(\d+) dual=(\d+) '
                 r'resident=(\d+) pulled=(\d+) paired=(\d+)')


def verify_images(root, cc, env, original, candidate, left, right, mode='resident209'):
    from maya_route190 import relocated

    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    paths = [root/(p.name+'.gguf.co') for p in (original, candidate)]
    require(pairs == [tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)],
            'changed a device image outside GGUF')
    a, b = [fetch_records(tool, path) for path in paths]
    require(len(a) == 79 and len(b) == 80 and a.keys() < b.keys(), 'GGUF entry count')
    add, = b.keys()-a.keys()
    entry = b[add]
    symbol, size, lds = {'resident209': ('part209', 40, 64), 'live152': ('live152', 32, 64),
                         'wave222': ('wave222', 32, 0)}[mode]
    require('q8k_'+symbol+'ILi2304' in add and entry['kernarg_segment_size'] == size and
            entry['group_segment_fixed_size'] == lds and not entry['private_segment_fixed_size'] and
            not entry['vgpr_spill_count'] and not entry['sgpr_spill_count'], 'unexpected Q8_K entry')
    if mode != 'resident209':
        import csv
        with (TOOLS.parent / 'docs/data/maya-wave222.csv').open() as stream:
            rows = {r['case']:r for r in csv.DictReader(stream)}
        generic, = [v for k, v in a.items() if 'q8k_quant_kernel' in k]
        require(generic['sha256'] == rows['control']['sha256'] and
                entry['sha256'] == rows['live' if mode == 'live152' else 'enabled']['sha256'],
                'quantizer differs from separate HIP build')
    moved = 0
    for name in a:
        if a[name] == b[name]:
            continue
        require(('mx_mv_kernel' in name or 'mx_set_kernel' in name) and
                dict(a[name], sha256='') == dict(b[name], sha256=''),
                'changed other entry ' + name)
        x, y = [relocated(tool, path, name, a[name]['text_bytes'], len(records), 32)
                for path, records in zip(paths, (a, b))]
        require(x == y, 'changed instructions or constants')
        moved += len(x[1])
    print(f'PASS  32 identical images, {len(a)} original GGUF kernels match after {moved} PC displacements',
          file=sys.stderr)
    print('Q8_K', mode, entry, file=sys.stderr)


def coverage(lines, active):
    data = None
    for line in lines:
        if 'ds4: resident209' not in line:
            continue
        m = TAG.fullmatch(line.rstrip('\r\n'))
        require(data is None and m and int(m[1]) == active, 'missing, repeated or wrong mode, or failed pilot')
        data = tuple(map(int, m.groups()[1:]))
    require(data, 'missing footer')
    visits, eligible, dual, resident, pulled, paired = data
    require(visits >= 256 and 0 < eligible <= visits and dual == eligible*active, 'insufficient dispatch')
    require(0 <= paired <= min(dual, resident, pulled) and bool(paired) == active, 'no mixed windows')
    require(resident+pulled <= 36*dual, 'invalid pick count')
    return data


def extract(tmp, path, headers, env, cxx):
    files = [path, headers/'ds4_gguf.cuh', headers/'ds4_gguf.cu']
    old = [p.read_bytes() for p in files]
    require(hashlib.sha256(old[2]).hexdigest() == live.SHA, 'wrong GGUF pin')
    cmd = ['git', 'apply', '--no-index', '--whitespace=error']
    for flags in (['--check'], [], ['--reverse', '--check'], ['--reverse']):
        sp.run(cmd+flags+[PATCH], cwd=path.parents[2], env=env, check=True)
        if not flags:
            model, header, gg = [p.read_text() for p in files]
    require(old == [p.read_bytes() for p in files], 'reverse mismatch')
    source = old[2].decode()
    live.support(tmp, source)
    from maya_split193 import order
    order(model, 'if (cap209 >= 0', 'd.sent209[l.il]) CK(cudaEventSynchronize(d.arrived209[l.il]))',
          'cudaEventRecord(d.route209[l.il], s)', 'cudaStreamWaitEvent(LD.cs, d.route209[l.il], 0)',
          'cudaMemsetAsync(LD.plan2, 0, T * kPicks * sizeof(*LD.plan2), LD.cs)',
          'pcie::stream_fetch_win(', 'true, LD.plan2, T, LD.blocks, LD.cs);',
          'cudaEventRecord(d.arrived209[l.il], LD.cs)', 'd.sent209[l.il] = true;', 'shared_down(d, l, T, FF, err)',
          'if (!side209)', 'pcie::stream_fetch_win(', 'mw.plan_ptr = d.plan_ptr;', 'gf::moe_win_group(mw, s);',
          'wa.plan_ptr = d.plan_ptr;', 'if (side209)', '!drain209.clean()', 'win_experts209(wa, s, true, d.plan_ptr, nullptr)',
          'cudaStreamWaitEvent(s, d.arrived209[l.il], 0)', 'mw.plan_ptr = side209->plan2;', 'gf::moe_win_group(mw, s);',
          'drain209.clean()', 'win_experts209(wa, s, false, side209->plan2, d.plan_ptr)', 'drain209.clean()',
          'snapshot209->check(T, resident, pulled)', 'if (ok_win) drain209.side = nullptr;')
    require('bool supports209(' in header and 'bool win_experts209(' in header, 'GGUF interface')
    order(gg, 'bool win_experts209(', 'if (!merge209)', '(mx_gu ? q8_quant : iq_act_quant)(a.x,',
          '!iq::gate_up(', 'if (live209)', 'q8k_part209<2304>', 'dim3(9, 6, (unsigned) a.T)',
          '!iq::down(', 'if (skip_combine)', 'mx_wait_kernel,', 'return win_experts_combine(a, s);')
    for start, end in [('    void lane_take_win(', '    // the stream lane:'),
                       ('        const bool zc = zc_ok(l, e)', '        J.t_done = now_ms();')]:
        require(slice_code(model, start, end) == slice_code(old[0].decode(), start, end), 'reader or split changed')
    gate = slice_code(model, '    bool armed209 =', '    int lane_class(')
    init = slice_code(model, '                    C.fixed209 =', '\n#endif')
    footer = slice_code(model, '        if ((armed209 || audit209)', '\n#endif')
    (tmp/'host.inc').write_text('#if 1\n'+gate+'    void start() { auto& C = ln_cls[0];\n'+init+
                               '\n    }\n    void finish() {\n'+footer+'\n    }\n')
    events = part(model, '                        if (d.sent209[l.il])', '                        CK(cudaMemsetAsync')
    events += part(model, '                        CK(cudaEventRecord(d.arrived209', '\n                    }')
    events += '\n' + part(model, '                        CK(cudaStreamWaitEvent(s, d.arrived209', '\n')
    (tmp/'events.inc').write_text(events+'\n')
    sim = (TOOLS/'maya_live152.cpp').read_text()
    prefix = part(sim, '#include <algorithm>', 'struct Scratch {').replace('using cudaStream_t = int;', 'using cudaStream_t = int*;')
    (tmp/'sim.inc').write_text(prefix+'static dim3 grid;\nstatic std::function<Task()> invoke;\n'+
                               part(sim,'static void block(bool active)', 'static void fallback_checks('))
    combine = function(gg, '__device__ __forceinline__ float combine(') + function(gg, 'struct CombArgs {') + ';\n'
    combine += function(gg, '__global__ void __launch_bounds__(128) mx_combine_kernel(')
    require(all(function(gg, key) == function(source, key) for key in
            ('struct CombArgs {', '__device__ __forceinline__ float combine(', '__global__ void __launch_bounds__(128) mx_combine_kernel(',
             'bool win_experts_combine(')), 'changed combine')
    (tmp/'combine.inc').write_text(combine.replace('__launch_bounds__(128)', ''))
    (tmp/'supports.inc').write_text('using namespace candidate;\n#define DS4_RESIDENT209\n'+
                                   function(gg, 'bool supports209(')+'#undef DS4_RESIDENT209\n')
    def quant(text, flags):
        body = part(text, '__device__ __forceinline__ int q8k_nearest(', 'void q8k_quant(const float*')
        body += function(text, 'bool iq_q8k()')
        return sp.check_output([cxx, '-E', '-P', '-x', 'c++', *['-D'+f for f in flags], '-'],
                               input=body, cwd=tmp, env=env, text=True)
    flags = ['MAYA_USE_HIP=1', 'MAYA_HIP_WAVE64=1', FLAG+'=1', 'MAYA_HIP_ARCHS="gfx906"']
    control, trial = quant(source, []), quant(gg, flags)
    require(quant(gg, []).split() == control.split(), 'generic quantizer changed')
    require(trial == quant(gg, flags+['__HIP_DEVICE_COMPILE__', '__gfx906__']), 'host/device disagreement')
    with (tmp/'quant.inc').open('w') as stream:
        for name, body in [('baseline', control), ('candidate', trial)]:
            body = body.replace('void __launch_bounds__(256)', 'Task').replace('void q8k_row209(', 'Task q8k_row209(')
            body = re.sub(r'(?m)^\s+q8k_row209\(', r'\n    return q8k_row209(', body).replace('return;', 'return {};')
            stream.write('namespace '+name+' {\n'+body+'\n}\n')


def tests(options):
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp, options.maya.resolve(), env, True)
        extract(tmp, path, headers, env, options.cxx)
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if options.sanitize else ['-O2']
        exe = tmp/'resident'
        sp.run([options.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', '-fno-fast-math', '-ffp-contract=off',
                *flags, '-I', tmp, TOOLS/'maya_resident209.cpp', '-o', exe], cwd=tmp, env=env, check=True)
        for enabled in (0, 1):
            proc = sp.run([exe, str(enabled)], cwd=tmp, env=dict(env, DS4_TEST_RESIDENT209=str(enabled),
                          DS4_TEST_RESIDENT209_AUDIT='1', DS4_STREAM_TOKEN_AB='0', DS4_IQ_Q8K='1'),
                          text=True, capture_output=True, timeout=120)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            lines = proc.stderr.splitlines()
            warning = 'ds4: resident209 incomplete launch, draining streams'
            require(lines.count(warning) == enabled*2, 'missing failure path')
            require(coverage([l for l in lines if l != warning], enabled) ==
                    (256,48,48*enabled,51*enabled,50*enabled,45*enabled), 'incorrect audit')
            if proc.stdout:
                print(proc.stdout.strip())
        print('PASS  enabled and disabled dispatch, source order, error cleanup and patch reversal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya', type=Path)
    source.add_argument('--log', type=Path)
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'clang++'))
    args = parser.parse_args()
    if args.log:
        require(not args.sanitize, '--sanitize requires --maya')
        with args.log.open(errors='replace') as stream:
            print('visits,eligible,dual,resident,pulled,paired')
            print(*coverage(stream, not args.control), sep=',')
    else:
        require(not args.control, '--control requires --log')
        tests(args)
