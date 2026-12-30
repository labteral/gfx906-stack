#!/usr/bin/env python3
"""Replay and cross-compile Qwen 4 Q4_K down destination reuse on top of fold278."""
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
import qwen4_fold278 as fold
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-dest285.patch'
TABLE = ROOT / 'docs/data/qwen4-dest285.csv'
TRIAL = 'b7d93ec04a7d7045e82b9c93b670f13959eeeb7d'
FLAG = 'STRATA_TEST_DEST285'
GUARD = fold.GUARD + ' && ' + FLAG + ' == 1'
TARGET = fold.down.TARGET


def restore(work, repo, env):
    _, control, install = fold.restore(work, repo, env)
    install()
    base, trial, apply = iq.overlay(work, env, PATCH, fold.TRIAL, TRIAL, FLAG, 2)
    require(control == base and GUARD in trial, 'dest285 must follow fold278')
    install(True)
    install()
    return base, trial, apply


def extract(base, trial):
    require('constexpr int LDS_RB = 64;' in base and 'constexpr int LDS_NT = 4;' in base, 'tile shape')
    control, change = [between(text, ' native_down_lds_kernel(', '\n}\n') for text in (base, trial)]
    load = between(change, GUARD, '#endif').split('\n', 1)[1]
    loop = between(change, 'for (int p = 0; p < LDS_RB / (2 * kWarps);', 'const uint8_t* w0 =')
    require(loop in control and change.index(GUARD) < change.index(loop), 'row guard changed')

    def after_sum(source):
        return between(source, 'fold278(s0, s1);', '\n                } else').split('\n', 1)[1]

    old, new = after_sum(control), after_sum(change)
    require(re.sub(r'#if STRATA_TEST_DEST285 == 1\n.*?#else\n(.*?)#endif\n', r'\1', new, flags=re.S) == old,
            'control writer changed')
    return f'''
#define {FLAG} 1
void stage(float *out, Layout L, Indices ent_dst, int c0, int cn, int tid,
           Exchange& exchange, float **saved) {{
{load}
    std::copy_n(dst285, 4, saved);
}}
template<class Block, class Store> void rows(Block blockIdx, int nrow, int warp, Store store) {{
    {loop}store(r0, r1, two);
    }}
}}
template<int NTC>
void original(float *out, Layout L, Indices ent_dst, int c0, int r0, int r1, bool two, int lane,
              float *s0, float *s1) {{
{old}
}}
template<int NTC>
void candidate(float **dst285, int r0, int r1, bool two, int lane, float *s0, float *s1) {{
{new}
}}
'''


def replay(work, base, trial, sanitize):
    correct = extract(base, trial)
    source = Path(__file__).with_suffix('.cpp').resolve()
    opt = ['-std=c++17', '-O2', '-I', work]
    if sanitize:
        opt += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    for old, new, expected in (('', '', 0), ('ix < cn', 'ix <= cn', 2),
                               ('tid & 63', 'tid & 31', 5), ('addr, j)', 'addr, 0)', 4),
                               ('addr >> 32', '(addr >> 32) ^ 1u', 4), ('if (two) dst285', 'if (false) dst285', 6)):
        require(correct.count(old) == 1 or expected == 0, 'missing mutation')
        (work / 'dest285.inc').write_text(correct.replace(old, new))
        exe = work / 'replay'
        sp.run([os.environ.get('CXX', 'c++'), *opt, source, '-o', exe], cwd=work, check=True)
        p = sp.run([exe], cwd=work, stdout=sp.PIPE, text=True)
        require(p.returncode == expected, 'destination replay failed at ' + old)
        if expected == 0:
            require(p.stdout == 'PASS  dest285 13184 waves, 3375104 pointers, 361080 outputs, '
                    '1376272 guards, 361080 to 32960 index expressions\n', 'incomplete destination coverage')
            print(p.stdout, end='')
    print('PASS  bad bounds, duplicate half-wave reads, stale index, high word and lost row rejected', flush=True)


def verify_addresses(text):
    ops = [s.split('//')[0].strip() for s in text.splitlines() if s.startswith('\t')]
    reads = [op for op in ops if op.startswith('v_readlane_b32 ')]
    expected = [f'v_readlane_b32 s{reg}, v{5-i%2}, {i//2}'
                for i, reg in enumerate((49, 50, 51, 52, 53, 60, 61, 62))]
    require(reads == expected, 'four pointer broadcasts')
    first = ops.index(expected[0])
    require(ops[first:first+8] == expected, 'nonconsecutive pointer broadcasts')
    load = 'global_load_dword v4, v[4:5], off'
    require(ops.count(load) == 1, 'destination gather')
    pos = ops.index(load)
    require(pos > 9 and ops[pos-9] == 'v_cmp_gt_i32_e32 vcc, s12, v17' and
            ops[pos-8] == 's_and_saveexec_b64 s[8:9], vcc' and
            ops[pos+1] == 's_waitcnt vmcnt(0)' and 's_or_b64 exec, exec, s[8:9]' in ops[pos:first],
            'destination mask and wait')
    require(sum(s == 's_barrier' for s in ops[:pos]) == 2, 'gather before activation copy')
    require(sum(s.startswith('global_load_dword ') for s in ops) == 9, 'destination read sites')


def geometry():
    # One 2048-row projection, regular path, full pairs. Count source expressions
    # and wave instructions separately. Neither counts cache lines or DRAM bytes.
    blocks, waves, passes = 2048 // 64, 256 // 64, 64 // 16
    for positions in range(1, 5):
        yield dict(positions=positions, outputs=2048 * positions, original_indices=2048 * positions,
                   shared_indices=blocks * waves * positions,
                   original_wave_loads=blocks * waves * passes * positions, shared_wave_loads=blocks * waves,
                   shared_lane_reads=blocks * waves * 8)


def table():
    base = fold.table()[1]
    trial = dict(base, arm='dest285', code_bytes=14068, instructions=2398, waits=109, vector_loads=81,
                 vgpr=62, sgpr=70, sha256='a99bd23cc143fd655ee9e660ddca430636803b7a2a46f99a7155917f2a7cf379')
    for path, data in [(TABLE, [base, trial]), (TABLE.with_name('qwen4-dest285-work.csv'), geometry())]:
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return [base, trial]


def compare(tool, first, second):
    rows = iq.compare(tool, first, second, baseline='fold278', label='dest285', target=TARGET,
                      target_sgpr=(68, 70), target_vgpr=(61, 62), offsets=(139, 43))
    require(rows == table(), 'compiled destination table differs')
    for co, check in ((first, fold.verify_destinations), (second, verify_addresses)):
        check(tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+TARGET, co))
    print('PASS  Q4_K down gather and four 64-bit destination broadcasts')


def rebuild(tmp, work, env, cc, inputs, apply):
    compare(*iq.compile_images(tmp, work, env, cc, inputs, apply, FLAG, ('dest285',),
                               common=('-D' + fold.FLAG + '=1',)))


if __name__ == '__main__':
    iq.cli(__doc__, table, restore, replay, rebuild)
