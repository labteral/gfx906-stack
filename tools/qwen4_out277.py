#!/usr/bin/env python3
"""Check contiguous Q8_1 copies for Qwen 4 Q4_K down projections on gfx906."""
import csv
import re
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
import qwen4_rows275 as gate
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-out277.patch'
TABLE = ROOT / 'docs/data/qwen4-out277.csv'
WORK = ROOT / 'docs/data/qwen4-out277-work.csv'
TRIAL = '21b617ac3e7b4413ac3fcc6a06b07b6181421c2b'
FLAG = 'STRATA_TEST_OUT277'
GUARD = iq.GUARD.replace(iq.FLAG, FLAG)
TARGET = ('_ZN6strata7kernels22native_down_lds_kernelILi12ELi256ELb0ELb0ELb0EEEvPKyPKiS5_S5_'
          'PK10block_q8_1NS0_18NativeExpertLayoutEPf')


def restore(work, repo, env):
    base, trial, apply = iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD, occurrences=1)
    hdr = work / 'engine/include/strata/quant/strata-quant-common.h'
    require('static_assert(sizeof(block_q8_1) == 36,' in hdr.read_text(), 'Q8_1 size')
    require('constexpr int LDS_NT = 4;' in base and 'else STRATA_DOWN_LDS_PDL(12);' in base, 'down dispatch')

    def snippet(src):
        body = between(src, ' native_down_lds_kernel(', '\n}\n')
        parts = body.split('__syncthreads();')
        require(len(parts) == 3 and 'sh_raw' in parts[1] and 'c0 * hb' in parts[1], 'staging boundaries')
        return parts
    before, after = snippet(base), snippet(trial)
    require(before[0] == after[0] and before[2] == after[2], 'scope')
    return before[1], after[1], apply


def geometry():
    for positions in range(1, 5):
        for packed, waves in enumerate(gate.wave_loads(16*positions)):
            reads = sum(waves)
            per_row = 48 if packed else 144
            require(reads == (positions*per_row+63)//64, 'partial wave')
            yield dict(arm='out277' if packed else 'base', positions=positions, payload_bytes=576*positions,
                       wave0=waves[0], wave1=waves[1], wave2=waves[2], wave3=waves[3],
                       loads=reads, stores=(packed+1)*reads, vm_waits=reads,
                       instructions=4*15+5*sum(bool(c) for c in waves)+(11+packed)*reads)


def check_asm(tool, co, packed):
    text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+TARGET, co)
    require(text.count('s_barrier') == 2, 'expected two down barriers')
    header, stage, _ = text.split('s_barrier')
    for inst in (f's_mul_i32 s23, s18, {3 if packed else 9}', 's_min_i32 s10, s8, 4',
                 's_mul_i32 s29, s23, s10', 'v_cmp_gt_i32_e32 vcc, s29, v0'):
        require(inst in header, 'down copy bounds')
    stride = '0xc00' if packed else '0x400'
    for inst in ('v_add_u32_e32 v7, 0x100, v7', 'v_cmp_le_i32_e32 vcc, s29, v7',
                 f'v_add_co_u32_e32 v4, vcc, {stride}, v4', f'v_add_u32_e32 v6, {stride}, v6'):
        require(inst in stage, 'copy stride')
    items = [(op, int(loc, 16), int(word, 16)) for op, loc, word in
             re.findall(r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ([0-9A-F]{8})', stage, re.M)]
    ops = [op for op, _, _ in items]
    branches = [i for i, op in enumerate(ops) if op.startswith(('s_branch','s_cbranch'))]

    def target(i):
        _, addr, word = items[i]
        delta = (word & 65535) - (65536 if word & 32768 else 0)
        return addr+4*(delta+1)

    # Each wave pays 15 instructions even if it skips the copy.
    # Active waves pay five more before entering the loop.
    back = 17 + packed
    require(len(ops) == 31+packed and branches == [1, back] and ops[1] == 's_cbranch_execz' and
            target(1) == items[back+1][1] and ops[back] == 's_cbranch_execnz' and
            target(back) == items[7][1], 'loop boundaries')
    traffic = [op for op in ops if op.startswith(('s_waitcnt', 'global_', 'flat_', 'ds_'))]
    stores = ['ds_write2_b32', 'ds_write_b32'] if packed else ['ds_write_b32']
    require(traffic == ['global_load_dwordx3' if packed else 'global_load_dword', 's_waitcnt',
                        *stores, 's_waitcnt'] and ops[7] == traffic[0] and
            's_waitcnt vmcnt(0)' in stage and 's_waitcnt lgkmcnt(0)' in stage, 'staging traffic')


def table():
    base = dict(arm='base', code_bytes=15564, instructions=2726, waits=216, nops=16,
                bpermute=140, swizzle=0, dpp_add=0, dpp_move=0, dots=200, perm=0, vector_loads=90,
                lds_reads=60, lds_writes=1, barriers=2, vgpr=61, sgpr=68, fixed_lds=0,
                private_bytes=0, spills=0, sha256='f1cc6732ff3450826c6bb491afe7fd46e22abedcc680cc8b40ee1b662e519865')
    trial = dict(base, arm='out277', code_bytes=15568, instructions=2724, lds_writes=2,
                 sha256='2ca1c4e9fd9ddf79b529a08692dc72e630a3108427a9d6ca048e6f575f2a4f69')
    for path, data in [(TABLE, [base, trial]), (WORK, geometry())]:
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return [base, trial]


def compare(tool, first, second):
    rows = iq.compare(tool, first, second, label='out277', target=TARGET, offsets=(0, 0))
    for co, packed in ((first, False), (second, True)):
        check_asm(tool, co, packed)
    require(rows == table(), 'compiled down table differs')
    print('PASS  gfx906 Q4_K down, Q8_1 wave loads, writes and waits')


if __name__ == '__main__':
    gate.main(restore=restore, compare=compare, table=table, flag=FLAG, label='out277')
