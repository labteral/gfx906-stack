#!/usr/bin/env python3
"""Check split window transfers, dispatch and acknowledgement without a GPU."""
import argparse
import hashlib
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

PATCH = Path(__file__).with_name('maya-split193.patch')
GUARD = '#if DS4_TEST_SPLIT193 == 1 && defined(__HIP_PLATFORM_AMD__)'
FETCH = '1af8921c49a1d069b7d957c0a1aa1640395716ff47178f519349d9ffdc4f5cb1'
FAILURES = ('glm_fast moe_win_group:', 'ds4 gguf win_experts', 'gguf win_experts failed',
            'split193 grouping failed', 'model state invalid, reload required')
MARK = re.compile(r'ds4: split193 end on=([01]) visits=(\d{1,15}) eligible=(\d{1,15}) '
                  r'split=(\d{1,15}) copied=(\d{1,15}) matrices=(\d{1,15})')


def coverage(lines, active):
    data = None
    for line in lines:
        require(not line.startswith(('ds4: PCIe lane: the device', 'ds4: PCIe lane: reading',
                                     'ds4: rank131 table rejected')) and
                not (line.startswith('ds4 landing:') and 'MISMATCH' in line), 'transfer or landing failure')
        require(not any(tag in line for tag in FAILURES), 'failed expert launch or invalid model state')
        if 'ds4: split193' not in line:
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
    original = [p.read_bytes() for p in files]
    old = [raw.decode() for raw in original]
    cmd = ['git', 'apply', '--no-index', '--whitespace=error']
    for flags in (['--check'], [], ['-R', '--check'], ['-R']):
        sp.run([*cmd, *flags, PATCH], cwd=tmp/'maya', env=env, check=True)
        if not flags:
            patched = [p.read_text() for p in files]
    require(original == [p.read_bytes() for p in files], 'patch reversal')
    model, pcie, gg, header = patched
    require(hashlib.sha256(pcie.encode()).hexdigest() == FETCH, 'changed split193 fetch')
    require('bool win_experts193(' in header, 'GGUF interface')
    # Every edit is additive and inside the same AMD-only switch. Removing it must restore the base exactly.
    for source, trial in zip(old, patched):
        require(re.sub(re.escape(GUARD)+r'\n.*?\n#endif\n', '', trial, flags=re.S) == source,
                'changed non-pilot code')
    layout = slice_code(pcie, 'constexpr int kPullEnt', '// the device\'s clock in ns')
    require(layout in old[1], 'changed shared layout')
    (tmp/'layout.inc').write_text(layout)
    (tmp/'base.inc').write_text(kernel(old[1]))
    (tmp/'kernel.inc').write_text(kernel(pcie).replace('if (tail193) return;', 'if (tail193) co_return;'))
    run = slice_code(model, GUARD+'\n                cudaEvent_t ready193 =',
                     '\n                }\n            }\n            if (mi == 0) st.experts')
    require('!wp.par' not in run and '&wp == &wplan && wp.async' in run and 'nm == 1' in run and
            '!rh_mir() && !hd_tok && !late' in run and 'D == 5120 && FF == 2304' in run and
            run.count('pcie::stream_phase193(') == 2 and run.count('cudaEventSynchronize(') == 1, 'dispatch')
    order(run, 'l.il >= 0 && l.il < 40', 'd.gate193[l.il] && d.down193[l.il]', 'drain193.arm(s, LD.cs, drain_flags);',
          'CK(cudaGetLastError());', 'if (d.sent193[l.il]) CK(cudaEventSynchronize(d.down193[l.il]));',
          'pcie::stream_phase193(', 's, false, audit193);', 'CK(cudaGetLastError());',
          'CK(cudaEventRecord(d.gate193[l.il], s));', 'CK(cudaStreamWaitEvent(LD.cs, d.gate193[l.il], 0));',
          'pcie::stream_phase193(', 'LD.cs, true, audit193);', 'CK(cudaGetLastError());',
          'CK(cudaEventRecord(d.down193[l.il], LD.cs));', 'd.sent193[l.il] = true;', 'ready193 = d.down193[l.il];',
          'gf::moe_win_group(mw, s);', 'if (ready193)', 'CK(cudaGetLastError());', 'if (!drain193.clean())',
          'return false;', 'if (ready193)', 'gg::win_experts193(wa, s, false, ready193) && drain193.clean();',
          'CK(cudaGetLastError());', 'if (ok_win) drain193.side = nullptr;', 'if (!ok_win)', 'return false;')
    order(gg, 'return win_experts193(a, s, skip_combine, nullptr);', 'bool win_experts193(',
          '(mx_gu ? q8_quant : iq_act_quant)(a.x,', 'launch_groups<GateUpK>',
          'if (!iq::gate_up(ia, groups, a.T, s)) return false;', '(mx_d ? q8_quant : iq_act_quant)(a.h,',
          'if (down193 && cudaStreamWaitEvent(s, down193, 0)', 'launch_groups<DownK>',
          'if (!iq::down(ia, groups, a.T, s)) return false;', 'mx_wait_kernel,', 'return win_experts_combine(a, s);')
    forward = slice_code(model, '    bool forward(const int* tk, int T, int logits_rows,', '        if (state_dirty) {')
    order(forward, 'if (is_drain_broken())', 'err = kDrainBroken;', 'return false;')
    # Execute the real submission path and the GGUF launch sequence with mocked stream and kernel calls.
    # Only the unrelated WinArgs setup and alternate formats are omitted.
    (tmp/'pipeline.inc').write_text(run[:run.index('                wa.grp_ptr =')] +
                                    run[run.index('                    bool ok_win = false;'):]+'\n')
    (tmp/'gg.inc').write_text(slice_code(gg, '    (mx_gu ? q8_quant : iq_act_quant)(a.x,', '\n}\n')+'\n')
    (tmp/'flags.inc').write_text(slice_code((headers/'ds4_cpu_prefill_state.hpp').read_text(),
                                            'struct ChunkDrainFlags {', '\n};')+'\n};\n')
    (tmp/'events.inc').write_text(slice_code(model, '    cudaEvent_t gate193[40]', '\n#endif')+'\n')
    for action, marker in [('create', 'CK(cudaEventCreateWithFlags(&d.gate193[i]'),
                           ('destroy', 'if (d.gate193[i]) cudaEventDestroy')]:
        start = model.rindex(GUARD, 0, model.index(marker))
        (tmp/(action+'.inc')).write_text(slice_code(model[start:], GUARD+'\n', '\n#endif')+'\n#endif\n')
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
        sp.run([opt.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, '-I', tmp, '-I', TOOLS,
                PATCH.with_name('maya_split193.cpp'), '-o', exe], cwd=tmp, env=env, check=True)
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
        events = sp.run([exe, 'events'], cwd=tmp, env=env, text=True, capture_output=True, timeout=30)
        if events.returncode:
            raise RuntimeError(events.stderr[-2000:])
        require(events.stderr.count('incomplete launch') == 22, 'submission failure coverage')
        print(events.stdout.strip())
        print('PASS  enabled and disabled dispatch, event order, error cleanup and patch reversal')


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
