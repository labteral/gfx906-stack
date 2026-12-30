#!/usr/bin/env python3
"""Exercise the public Maya prefill ring on one CPU thread with a simulated HIP runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from maya_anchor135 import PIN
from maya_cpu_offline import PUBLIC, TOOLS, require, slice_code
from maya_hip_build import build_env
from maya_split193 import order

MODEL = 'src/ds4/ds4_model.cu'
PATCH = HERE / 'maya-ring213.patch'
GUARD = '#if DS4_TEST_RING213 == 1 && defined(__HIP_PLATFORM_AMD__)'
AMD = '-D__HIP_PLATFORM_AMD__=1'
ON = '-DDS4_TEST_RING213=1'
FOOTER = re.compile(r'ds4: ring213 device=(\d+) slots=(\d+) dma=(\d+) used=(\d+) fill_retry=(\d+) free_busy=(\d+)')


def sources(tmp, maya, env):
    # Only object reads use the local Git repository. Everything else uses a disposable flat tree.
    def show(name):
        return sp.check_output(['git', '-C', maya, 'show', '--no-textconv', '--no-ext-diff', f'{PIN}:{name}'],
                               cwd=tmp, env=env)

    compat = show('include/maya/hip_compat/cuda_runtime.h').decode()
    for name in ('EventQuery', 'EventRecord', 'StreamWaitEvent', 'EventSynchronize', 'StreamSynchronize'):
        require(f'#define cuda{name} hip{name}' in compat, 'HIP mapping changed for ' + name)
    path = tmp / MODEL
    path.parent.mkdir(parents=True)
    path.write_bytes(show(MODEL))

    def apply(patch, *flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, patch], check=True, cwd=tmp, env=env)

    for label in ('plan105', 'cache123', 'rank131'):
        apply(TOOLS / f'maya-{label}.patch')
    public = path.read_bytes()
    require(hashlib.sha256(public).hexdigest() == PUBLIC, 'public 105+123+131 digest')
    patch = PATCH.read_text()
    require(patch.startswith(f'--- a/{MODEL}\n+++ b/{MODEL}\n') and
            not re.search(r'^(?:diff |--- |\+\+\+ |-)', patch.split('\n', 2)[2], re.M), 'unexpected patch target or deletion')
    apply(PATCH, '--check')
    apply(PATCH)
    trial = path.read_text()
    apply(PATCH, '--reverse', '--check')
    apply(PATCH, '--reverse')
    require(path.read_bytes() == public, 'reverse did not reproduce public bytes')
    base = public.decode()
    additions = re.compile('^' + re.escape(GUARD) + r'\n.*?^#endif\n', re.M | re.S)
    stripped, count = additions.subn('', trial)
    require(stripped == base and count == 7, 'non-pilot source changed')
    added = ''.join(additions.findall(trial))
    require(not any(x in added for x in
                    ('EventSynchronize', 'StreamSynchronize', 'DeviceSynchronize', 'EventCreate', 'EventDestroy')),
            'unexpected wait or event lifetime change')
    require(added.count('cudaEventQuery(') == 3 and 'cudaStreamWaitEvent(' not in added and
            'cudaEventRecord(' not in added and 'std::getenv("DS4_TEST_RING213")' not in added,
            'unexpected event or activation path')
    print('PASS  pinned Maya 105+123+131, HIP aliases, additive AMD guard and byte-exact reversal')
    return base, trial


def extract(src):
    # Preserve absolute indices, routing, slot admission, event operations, kicks, reset and batching.
    # Substitute only I/O job construction, a bounds kernel launch and scheduler sleeps in these paths.
    order(src, '    bool layer_chunk(', 'cudaStream_t s = d.st;', 'const bool do_am_ov =',
          '&& !c.flow &&', '}   // end else (!do_am_ov)', 'if (c.flow && pump_wait)',
          'if (!flow_pump(c, err))', 'CK(cudaEventSynchronize(c.ev_bounds))', 'else CK(cudaStreamSynchronize(s))',
          'if (!flow_layer(d, c, L0,')
    require(src.count('flow_layer(') == 2, 'new flow_layer caller needs a bounds proof')
    order(src, '    bool run_dev_chunks(', 'cudaStream_t s = d.st;', 'if (c.flow) {',
          'CK(cudaStreamSynchronize(s));', 'CK(cudaStreamSynchronize(c.cs));', 'if (!flow_reset_storage(c))',
          'flow_spec(c, k, il,', 'if (!flow_pump(c, err))', 'if (c.lm) return run_dev_layers(')
    order(src, '    bool flow_pump(', 'prev >= c.n_dma', 'cudaEventQuery(c.stage_ev', 'CK(q);',
          'c.n_dma < c.n_comp + R', 'cudaStreamWaitEvent(c.cs, c.ring_free[r]', 'flow_copy_parts(',
          'cudaEventRecord(c.ring_fill[r], c.cs)', 'cudaEventRecord(c.stage_ev', '++c.n_dma;',
          '    bool flow_layer(', 'if (bc[n] > bc[0])', 'cudaStreamWaitEvent(s, c.ring_fill[(i1 - 1) % R]',
          'if (!run_set(', 'cudaEventRecord(c.ring_free[i % R], s)', 'kick(s);', 'c.n_comp = i1;')
    ck = slice_code(src, '#define CK(call)', '\nnamespace {')
    chunk = (slice_code(src, '    uint8_t* ring = nullptr;', '    cudaEvent_t filled[') +
             slice_code(src, '    uint8_t* stage = nullptr;', '    std::unique_ptr<Pool> readers;') +
             slice_code(src, '    double stream_bytes = 0;     // the experts streamed', '\n};'))
    init = (slice_code(src, '                    cp->S = cp->ring_n;', '                    if (!halloc(') +
            slice_code(src, '                    cp->stage_item.assign(', '                    // (a region is written again'))
    body = (slice_code(src, '    static Chunk::Item& fit(', '    // what member m of l') +
            slice_code(src, '    int flow_mi(', '    // (the RAM store) a flow item') +
            slice_code(src, '    bool flow_reset_storage(', '    // Optional per-slice descriptor'))
    jobs = slice_code(body, '                const Layer& l = L[(size_t) it.il];', '\n            }\n            ++c.n_read;')
    require('c.io->push(jobs, nj);' in jobs and 'cuda' not in jobs, 'unexpected device operation in I/O jobs')
    body = body.replace(jobs, '                submit_read(c, it);')
    body = re.sub(r'^        IoQueue::Job jobs\[.*\n', '', body, flags=re.M)
    body = body.replace('write_bc64_kernel<<<1, 64, 0, s>>>', 'write_bc64_kernel')
    start = slice_code(src[src.index('    bool run_dev_chunks('):], '            CK(cudaStreamSynchronize(s));\n'
                       '            CK(cudaStreamSynchronize(c.cs));', '            c.fl_layers.clear();')
    bounds = slice_code(src, '        if (c.flow && pump_wait)', '        std::vector<int> b((size_t) n_vs + 1, 0);')
    record = slice_code(src[src.index('        bool gate_done = false;\n', src.index('    bool layer_chunk(')):],
                        '        if (c.ev_bounds != nullptr) CK(cudaEventRecord(c.ev_bounds, s));',
                        '        // (MAYA_MIXED_HELPER, DS4_RHELPER_PROMPT:')
    stats = src[src.index('        if (o.verbose || std::getenv("DS4_FLOW_STATS") != nullptr) {'):]
    audit = slice_code(stats, '                if (!c.flow) continue;', '                const double db =')
    methods = (body + '\n    bool init_events(Chunk* cp, std::string& err) {\n' + init +
               '        return true;\n    }\n    bool start(Chunk& c, cudaStream_t s, std::string& err) {\n' +
               start + '        return true;\n    }\n'
               '    bool route(Chunk& c, cudaStream_t s, bool pump_wait, std::string& err) {\n' +
               record + bounds + '        return true;\n    }\n'
               '    void report(const Chunk& c) {\n        for (size_t di = 0; di < 1; ++di) {\n' +
               audit + '        }\n    }\n')
    methods = methods.replace('std::this_thread::yield();', 'advance();').replace(
        'std::this_thread::sleep_for(std::chrono::microseconds(50));', 'advance();')
    require(methods.count(GUARD) + chunk.count(GUARD) == src.count(GUARD), 'edited code outside fixture')
    return {'ck.inc': ck, 'chunk.inc': chunk, 'methods.inc': methods}


def combine(tmp, maya, env):
    def show(name):
        return sp.check_output(['git', '-C', maya, 'show', '--no-textconv', '--no-ext-diff',
                                f'{PIN}:src/ds4/ds4_{name}'], cwd=tmp, env=env, text=True)
    src = show('kernels.cu')
    require('constexpr int kThreads = 256;' in src and 'constexpr int kPicks = 8;' in show('kernels.cuh'),
            'combine dimensions changed')
    require('pdl_launch(moe_combine_f4_kernel, T, kThreads' in src and
            'bool lane_parity_on() {\n#if defined(MAYA_USE_HIP)\n    return false;' in show('gguf.cu'),
            'check the HIP accumulation path')
    f4 = slice_code(src, '__global__ void __launch_bounds__(kThreads) moe_combine_f4_kernel',
                    '__global__ void moe_combine_kernel')
    exact = slice_code(src, '__global__ void moe_combine_x_kernel', 'void moe_combine_x(long long*')
    (tmp / 'combine.inc').write_text(f4.replace('#pragma unroll\n', '') + exact)


def verify_order(stdout):
    from maya_room219 import reductions
    pattern = (r'PASS  slots=(\d+) batches=(\d+) fp32_changed=(\d+)/(\d+) fixed_changed=(\d+) '
               r'fixed_vs_original=(\d+) max_delta=(\S+)')
    matches = re.findall(pattern, stdout)
    require([tuple(map(int, row[:6])) for row in matches] ==
            [tuple(r.values()) for r in reductions()], 'synthetic prompt order changed')
    require(all(float.fromhex(r[6]) == (0 if i == 0 else 2**-22) for i, r in enumerate(matches)),
            'maximum absolute shift changed')


def tests(args):
    with tempfile.TemporaryDirectory(prefix='ring213-') as work:
        tmp = Path(work).resolve()
        env = build_env(tmp)
        env.update(GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1',
                   CLANG_MODULE_CACHE_PATH=str(tmp / 'modules'), OMP_NUM_THREADS='1')
        base, trial = (extract(x) for x in sources(tmp, args.maya.resolve(), env))
        combine(tmp, args.maya.resolve(), env)

        def preprocess(files, *flags):
            return sp.check_output([args.cxx, '-E', '-P', '-x', 'c++', '-std=c++20', *flags, '-'],
                                   input='\n'.join(files.values()), cwd=tmp, env=env, text=True).split()

        control = preprocess(base)
        for switches in ((), (AMD,), (ON,), (ON, '-D__HIP_PLATFORM_NVIDIA__=1'),
                         (AMD, '-DDS4_TEST_RING213=0'), (AMD, '-DDS4_TEST_RING213=2')):
            require(preprocess(trial, *switches) == control, 'unexpected control mode ' + str(switches))
        enabled = preprocess(trial, AMD, ON)
        require(enabled != control and enabled == preprocess(trial, AMD, ON, '-D__HIP_DEVICE_COMPILE__=1'),
                'inconsistent AMD gate')
        print('PASS  undefined, 0, 2, generic and NVIDIA controls, AMD host/device preprocessing')
        flags = ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if args.sanitize else ['-O2']
        for active, files in ((0, base), (0, trial), (1, trial)):
            for name, code in files.items():
                (tmp / name).write_text(code)
            exe = tmp / 'ring213'
            sp.run([args.cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', *flags, AMD,
                    '-DDS4_TEST_RING213=' + str(active), '-I', tmp, HERE / 'maya_ring213.cpp', '-o', exe],
                   cwd=tmp, env=env, check=True)
            for stats in (False, True):
                settings = dict(env, DS4_TEST_RING213=str(1-active))
                if stats:
                    settings['DS4_FLOW_STATS'] = '1'
                result = sp.run([exe], cwd=tmp, env=settings, capture_output=True, text=True, timeout=60)
                require(not result.returncode, result.stdout + result.stderr)
                if active:
                    verify_order(result.stdout)
                lines = result.stderr.splitlines()
                require(len(lines) == int(active and stats), 'unexpected diagnostics: ' + result.stderr)
                if lines:
                    match = FOOTER.fullmatch(lines[0])
                    require(match and tuple(map(int, match.groups()[:4])) == (0, 4, 12, 12) and
                            int(match[5]) > 0 and int(match[6]) > 0, 'incorrect audit: ' + lines[0])
                if stats and files is trial:
                    print(result.stdout.strip())
        print('PASS  original and compiled-out control agree, runtime cannot switch modes, opt-in audit printed once' +
              (', ASan + UBSan' if args.sanitize else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--maya', required=True, type=Path, help='local pinned Maya Git repository')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'clang++'))
    tests(parser.parse_args())
