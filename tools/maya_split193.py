#!/usr/bin/env python3
"""Check split window transfers, dispatch and acknowledgement without a GPU."""
import argparse
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ack177 import kernel
from maya_cache_replay import require
from maya_cpu_offline import TOOLS, public_tree, slice_code
from maya_hip_build import build_env

PATCH = TOOLS/'maya-split193.patch'
MARK = re.compile(r'ds4: split193 end on=([01]) visits=(\d{1,15}) eligible=(\d{1,15}) '
                  r'split=(\d{1,15}) copied=(\d{1,15}) matrices=(\d{1,15})')


def coverage(lines, active):
    data = None
    for line in lines:
        require(not line.startswith(('ds4: PCIe lane: the device', 'ds4: PCIe lane: reading',
                                     'ds4: rank131 table rejected')) and
                not (line.startswith('ds4 landing:') and 'MISMATCH' in line), 'transfer or landing failure')
        if not line.startswith('ds4: split193'):
            continue
        m = MARK.fullmatch(line.rstrip('\r\n'))
        require(data is None and m, 'invalid or repeated audit, or incomplete launch')
        enabled, visits, eligible, split, copied, n = map(int, m.groups())
        require(enabled == active and 0 < eligible <= visits and split == active*eligible,
                'inactive or incorrect dispatch')
        require(0 <= copied <= split and copied <= n <= 16*copied and bool(n) == active,
                'no actual down matrices or invalid acknowledgements')
        data = (visits, eligible, split, copied, n)
    require(data, 'missing split193 footer')
    return data


def order(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def extract(tmp, path, headers, env):
    files = [path, headers/'ds4_pcie.cuh', headers/'ds4_gguf.cu', headers/'ds4_gguf.cuh']
    old = [p.read_text() for p in files]
    cmd = ['git', 'apply', '--no-index', '--whitespace=error']
    sp.run([*cmd, PATCH], cwd=tmp/'maya', env=env, check=True)
    model, pcie, gg, _ = [p.read_text() for p in files]
    sp.run([*cmd, '-R', PATCH], cwd=tmp/'maya', env=env, check=True)
    require(old == [p.read_text() for p in files], 'patch reversal')
    layout = slice_code(pcie, 'constexpr int kPullEnt', '// the device\'s clock in ns')
    require(layout in old[1], 'changed shared layout')
    (tmp/'layout.inc').write_text(layout)
    (tmp/'base.inc').write_text(kernel(old[1]))
    (tmp/'kernel.inc').write_text(kernel(pcie).replace('if (tail193) return;', 'if (tail193) co_return;'))
    run = slice_code(model, '                Drain193 drain193;', '                    if (!ok_win) {')
    require('!wp.par' not in run and '&wp == &wplan && wp.async' in run and 'nm == 1' in run and
            'D == 5120 && FF == 2304' in run and run.count('pcie::stream_phase193(') == 2, 'dispatch')
    order(run, 'drain193.side = LD.cs;', 'pcie::stream_phase193(', 's, false, audit193);',
          'CK(cudaEventRecord(d.gate193, s));', 'CK(cudaStreamWaitEvent(LD.cs, d.gate193, 0));',
          'pcie::stream_phase193(', 'LD.cs, true, audit193);', 'CK(cudaEventRecord(d.down193, LD.cs));',
          'ready193 = d.down193;', 'gf::moe_win_group(mw, s);', 'if (ready193)',
          'gg::win_experts193(wa, s, false, ready193);', 'if (ok_win) drain193.side = nullptr;')
    order(gg, 'bool win_experts193(', '(mx_gu ? q8_quant : iq_act_quant)(a.x,', 'iq::gate_up(ia,',
          '(mx_d ? q8_quant : iq_act_quant)(a.h,', 'if (down193 && cudaStreamWaitEvent(s, down193, 0)',
          'launch_groups<DownK>', 'iq::down(ia,', 'mx_wait_kernel,', 'return win_experts_combine(a, s);')
    order(pcie, 'if (copy == 4)', '->pad[0] = n193;', '->pad[1] = seq;', '__threadfence_system();',
          '->done = seq;', 'if (tail193) return;', 'wplan[e] =', 'tail ? (audit ? 4 : 3) : 2')
    for start, end in [('    void lane_take_win(', '    // the stream lane:'),
                       ('        const bool zc = zc_ok(l, e)', '        J.t_done = now_ms();')]:
        require(slice_code(model, start, end) == slice_code(old[0], start, end), 'split or reader changed')
    gate = slice_code(model, '    bool armed193 =', '    int lane_class(')
    init = slice_code(model, '                    C.fixed193 =', '\n#endif')
    drain = slice_code(model, '        if ((armed193 || audit193)', '\n#endif')
    receipt = slice_code(model, '        if (audit193 && armed193 && J.seq)', '\n#endif')
    (tmp/'launch.inc').write_text('#if DS4_TEST_SPLIT193 == 1\n' + gate +
        '    void start() { auto& C = ln_cls[0];\n'+init+'\n    }\n    void drain() {\n'+drain+
        '\n    }\n    void receipt(const volatile Pull* vp) { auto& J = ln_job;\n'+receipt+'\n    }\n')


def tests(opt):
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp, opt.maya.resolve(), env, False)
        extract(tmp, path, headers, env)
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        exe = tmp/'split'
        sp.run([opt.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, '-I', tmp,
                TOOLS/'maya_split193.cpp', '-o', exe], cwd=tmp, env=env, check=True)
        for enabled in (False, True):
            proc = sp.run([exe], cwd=tmp, env=dict(env, DS4_TEST_SPLIT193=str(int(enabled)),
                          DS4_TEST_SPLIT193_AUDIT='1', DS4_STREAM_TOKEN_AB='0'),
                          text=True, capture_output=True, timeout=90)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            require(coverage(proc.stderr.splitlines(), enabled) == (256,48,48*enabled,int(enabled),4*enabled),
                    'incorrect audit')
            print(proc.stdout.strip())
        fail = sp.run([exe,'drain'], cwd=tmp, env=env, check=True, text=True, capture_output=True)
        require(fail.stderr.count('incomplete launch') == 2, 'stream cleanup')
        print('PASS  enabled and disabled dispatch, event order and error cleanup')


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
            print('visits,eligible,split,copied,matrices')
            print(*coverage(stream, not args.control), sep=',')
    else:
        require(not args.control, '--control requires --log')
        tests(args)
