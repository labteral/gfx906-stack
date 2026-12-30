#!/usr/bin/env python3
"""Check an opt-in single-position Q4_K down projection for the Qwen 4 expert path."""
from collections import Counter
import csv
from fractions import Fraction
import os
from pathlib import Path
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
import qwen4_fold278 as fold
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-slots291.patch'
TABLE = ROOT / 'docs/data/qwen4-slots291.csv'
WORK = TABLE.with_name('qwen4-slots291-work.csv')
MIX = TABLE.with_name('qwen4-slots291-groups.csv')
TRIAL = '4d0348bf2ff636d3ed36592c503904d7cb613034'
FLAG = 'STRATA_TEST_SLOTS291'
GUARD = fold.GUARD + ' && ' + FLAG + ' == 1'
TARGET = fold.down.TARGET


def restore(work, repo, env):
    _, before, install = fold.restore(work, repo, env)
    install()
    base, trial, apply = iq.overlay(work, env, PATCH, fold.TRIAL, TRIAL, GUARD, 2)
    require(before == base, 'expected fold278')
    install(True)
    install()
    return base, trial, apply


def extract(base, trial):
    require('constexpr int LDS_RB = 64;' in base and 'constexpr int LDS_NT = 4;' in base,
            'unexpected block shape')
    dot = between(base, '__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(', '\n}\n') + '\n}\n'
    k = between(base, '__device__ __forceinline__ void k_scale_min(', '\n}\n') + '\n}\n'
    q4 = between(base, 'template<int TY> struct S27;', 'template<> struct S27<13>')
    helper = between(trial, GUARD, '#endif').split('\n', 1)[1]
    ref = between(base, '__device__ __forceinline__ float warp_sum(float v)', '\n}\n') + '\n}\n'
    reduce = between(base, fold.GUARD, '#endif').split('\n', 1)[1]
    read = dot + k + q4 + helper + (ref + reduce).replace('float ', 'Wave ')
    read = read.replace('__device__ ', '').replace('__forceinline__ ', '')
    kernel = between(trial, ' native_down_lds_kernel(', '\n}\n')
    body = between(kernel, GUARD, '#endif').split('\n', 1)[1]
    # The CPU fixture first stages all 256 threads, then captures the input
    # to the actual reduction and finally feeds its outputs to the writer.
    copy = between(body, 'if (tid < 48)', '__syncthreads();') + '__syncthreads();'
    require(body.count('fold278(s0, s1);') == body.count('__syncthreads();') == 1,
            'unexpected barrier or reduction')
    body = body.replace(copy, 'entered = true;\n            if constexpr (Phase == 0) {\n                ' +
                        copy.split('__syncthreads')[0] + '    return;\n            }')
    body = body.replace('fold278(s0, s1);', '''if constexpr (Phase == 1) {
                    sums[tid/64][p][0][0].x[tid%64] = s0[0];
                    sums[tid/64][p][1][0].x[tid%64] = s1[0];
                    continue;
                }
                s0[0] = sums[tid/64][p][0][0].x[tid%64];
                s1[0] = sums[tid/64][p][1][0].x[tid%64];''')
    return read, body


def replay(work, base, trial, sanitize):
    read, body = extract(base, trial)
    opts = ['-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-fno-strict-aliasing','-I',work]
    if sanitize:
        opts += ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
    source = Path(__file__).with_suffix('.cpp').resolve()
    exe = work / 'replay'
    for old, new, expected in (('', '', 0), ('0x07060302u','0x07060203u',2), ('tid < 48','tid < 47',3),
                               ('e1 - e0 == 1','e1 - e0 <= 2',3), ('* 64 <= L.n_embd','* 64 <= L.n_embd + 1',3),
                               ('sh_raw + kbx * 8','sh_raw + kbx * 0',4),
                               ('0x104','0x103',5), ('ent_dst[e0]','ent_dst[0]',6)):
        require(not old or (read+body).count(old)==1, 'missing mutation '+old)
        (work/'read291.inc').write_text(read.replace(old,new))
        (work/'slots291.inc').write_text(body.replace(old,new))
        sp.run([os.environ.get('CXX','c++'),*opts,source,'-o',exe],cwd=work,check=True)
        result = sp.run([exe],cwd=work,text=True,stdout=sp.PIPE)
        require(result.returncode == expected, f'wrong result for {old!r}, exit {result.returncode}')
        if not old:
            require(result.stdout == 'PASS  slots291 headers=2473984 partials=2310144 stores=72192 '
                    'guards=563052 copies=1128 fallbacks=14232\n', 'incomplete slots291 replay')
            print(result.stdout,end='',flush=True)
    print('PASS  bad scales, copy, group, row bound, Q8 block, reduction and destination rejected',flush=True)


def instructions(text, length):
    """Decode instruction boundaries and signed PC-relative branches in the pinned kernels."""
    rows = re.findall(r'^\s*([a-z]\w+[^\n]*?)// ([\dA-Fa-f]+): ([0-9A-F]{8})',text,re.M)
    ops = [r[0].strip() for r in rows]
    pc = {int(r[1],16): i for i,r in enumerate(rows)}
    require(len(pc)==len(rows)==length,'wrong disassembly length')
    jumps = {}
    for location,i in pc.items():
        cmd = ops[i]
        if 'branch' in cmd:
            word = int(rows[i][2],16) & 65535
            require(word == int(cmd.split()[1]) & 65535,'branch displacement')
            off = word - (65536 if word>=32768 else 0)
            target = location + 4*(off+1)
            require(target in pc,'branch to non-instruction')
            jumps[i] = pc[target]
    return ops, jumps


def decode(text, candidate):
    ops, jumps = instructions(text, 2778 if candidate else 2527)
    offset = 251 if candidate else 0
    for i,op in [(90,'s_min_i32 s12, s8, 4'),(92,'v_cmp_gt_i32_e32 vcc, s31, v0'),
                 (94,'s_barrier'),(124,'s_cmp_lt_i32 s24, 3'),(126,'s_barrier'),
                 (171,'s_cmp_eq_u32 s31, 4'),(182,'v_cmp_gt_i32_e32 vcc, s16, v4'),
                 (190,'v_cmp_gt_i32_e64 s[8:9], s16, v10'),(204,'s_cmp_lt_i32 s12, 2')]:
        require(ops[i+offset]==op,'regular group condition changed')
    if candidate:
        for i,op in [(26,'s_cmp_eq_u32 s0, 1'),(29,'s_cmp_eq_u64 s[18:19], 0x200'),
                     (32,'s_cmp_eq_u64 s[20:21], 0x120'),(54,'v_cmp_le_i64_e32 vcc, s[0:1], v[1:2]'),
                     (59,'v_cmp_gt_u32_e32 vcc, 48, v0'),(78,'s_barrier'),
                     (153,'s_add_u32 s8, s8, 0x1200'),(155,'s_cmpk_eq_i32 s8, 0x4800')]:
            require(ops[i]==op,'single group condition changed')
        require([i for i,op in enumerate(ops[:279]) if op.startswith('ds_read')]==[113,131,133]
                and [i for i,op in enumerate(ops[:158]) if op.startswith('v_dot4')]==[139,141,143,144]
                and jumps[275]==152 and jumps[157]==276,'activation or row loop changed')
    return ops, jumps


def path(ops, jumps, candidate, n, wave):
    """Follow reviewed branches for one full 64-row block and one nonempty chunk.

    Keys are zero-based instruction indices. The complete kernel digests pin
    the register allocation, branch conditions and loop layout they refer to.
    """
    require(1<=n<=4 and 0<=wave<4,'unsupported group shape')
    choice = {5:False,15:False}  # valid group, nonempty
    if candidate:
        choice.update({36:n==1,47:n!=1,278:n==1})
    if candidate and n==1:
        # Full tile. Only wave zero has any of the first 48 threads.
        # Lane zero in both halves writes on every one of the four passes.
        choice.update({56:False,61:wave!=0,157:iter((False,False,False,True)),265:False})
    else:
        # 144 words per position, 256 threads per pass. The generic tail
        # has the same branch indices displaced by the new prefix.
        copies = (144*n + 255 - 64*wave)//256
        normal = {
            88:True,96:copies==0,112:iter([True]*(copies-1)+[False]),
            # nb=2, regular 32-lane path, both output rows valid.
            127:True,141:True,162:True,180:iter((False,False,False,True)),185:False,
            206:n>=2,208:True,907:True,214:n!=1,217:n==2,220:n==4,606:n!=2,212:n==4,
            # Exactly one weight item per lane. At each writer skip the
            # branch for a missing second row and keep the full pair.
            1399:False,1546:False,1568:False,1588:False,
            612:False,806:False,838:False,860:True,878:False,
            228:False,473:False,519:False,541:True,559:False,599:False,
            917:False,1213:False,1273:False,1295:True,1313:False,1355:True,1373:False}
        choice.update({k+(251 if candidate else 0):v for k,v in normal.items()})
    return follow(ops, jumps, choice, n)


def follow(ops, jumps, choice, n):
    count = walk_wave(ops, jumps, choice)
    require(count['global_store_dword']==8*n and count['ds_swizzle_b32']==8*n and
            count['v_add_f32_dpp']==24*n and count['v_mov_b32_dpp']==8*n,
            'lost reduction or output')
    return count


def walk_wave(ops, jumps, choice, *, limit=4096):
    """Follow reviewed branch decisions for one wave through the kernel exit."""
    count = Counter()
    i = 0
    for _ in range(limit):
        op = ops[i].split()[0]
        count[op] += 1
        if op=='s_endpgm':
            return count
        if i in jumps:
            take = True if op=='s_branch' else choice.get(i)
            if take is not None and not isinstance(take,bool):
                take = next(take,None)
            require(isinstance(take,bool),'unexpected conditional branch')
            if take:
                i = jumps[i]
                continue
        i += 1
    raise ValueError('branch trace failed to exit')


def report(text, candidate):
    ops,jumps = decode(text,candidate)
    return block_counts('slots291' if candidate else 'fold278',
                        lambda n,w: path(ops,jumps,candidate,n,w))


def block_counts(arm, walk):
    for n in range(1,5):
        c = sum((walk(n,w) for w in range(4)),Counter())
        def total(prefix):
            return sum(value for op,value in c.items() if op.startswith(prefix))
        yield dict(arm=arm,positions=n,outputs=64*n,
                   instructions=sum(c.values()),waits=c['s_waitcnt'],nops=c['s_nop'],
                   barriers=c['s_barrier'],dots=c['v_dot4_i32_i8'],perm=c['v_perm_b32'],
                   vector_loads=total(('flat_load','global_load')),lds_reads=total('ds_read'),
                   lds_writes=total('ds_write'),swizzle=c['ds_swizzle_b32'],stores=c['global_store_dword'])


def compare(tool, first, second):
    rows = iq.compare(tool,first,second,baseline='fold278',label='slots291',target=TARGET,offsets=(139,43))
    results = []
    for candidate,co in enumerate((first,second)):
        text = tool('llvm-objdump','-d','--no-show-raw-insn','--disassemble-symbols='+TARGET,co)
        if not candidate:
            fold.verify_destinations(text)
        results.extend(report(text,candidate))
    return rows,results


def bounds(rows, width, groups):
    """Bound the instruction ratio under two constraints on mean group counts.

    At a vertex at most two widths are nonzero. The denominator is positive
    and a mixture's ratio lies between the ratios of its constituent vertices.
    """
    entries = width*8
    require(1<=width<=4 and 8<=groups<=entries,'invalid expert counts')
    candidates = []
    for lo in range(1,width+1):
        for hi in range(lo,width+1):
            if not lo*groups<=entries<=hi*groups:
                continue
            larger = Fraction(entries-lo*groups,hi-lo) if hi!=lo else Fraction(0)
            smaller = groups-larger
            single = smaller if lo==1 else Fraction(0)
            old,new = (smaller*rows[arm+lo-1]['instructions'] + larger*rows[arm+hi-1]['instructions']
                       for arm in (0,4))
            candidates.append((single,(old-new)/old))
    require(candidates,'no feasible mix')
    singles,savings = zip(*candidates)
    return min(singles),max(singles),min(savings),max(savings)


def mixtures(rows):
    # Rounded group counts from the Pro VII profile. Treat each as a scenario,
    # with all top-eight selections served once by this kernel.
    source = (ROOT/'docs/report-qwen4-gfx906.md').read_text()
    table = between(source,'| Width T | Image | Final build | Distinct experts per layer |','\n\n')
    for width,values in enumerate(('8.0','12.7','17.0','20.1 - 20.6'),1):
        require(any(s.startswith(f'| {width} |') and s.endswith(f'| {values} |')
                    for s in table.splitlines()),'historical route count changed')
        for raw in values.split(' - '):
            lo,hi,best_low,best_high = bounds(rows,width,Fraction(raw))
            yield dict(window=width,entries=8*width,distinct=raw,min_single=f'{float(lo):.3f}',
                       max_single=f'{float(hi):.3f}',min_reduction_pct=f'{100*float(best_low):.3f}',
                       max_reduction_pct=f'{100*float(best_high):.3f}')


def recorded():
    base = fold.table()[1]
    trial = dict(base,arm='slots291',code_bytes=16276,instructions=2778,waits=141,nops=25,
                 swizzle=22,dpp_add=66,dpp_move=22,dots=212,perm=4,vector_loads=101,
                 lds_reads=63,lds_writes=3,barriers=3,
                 sha256='3e1510438a46b28e1b861f0f61786feba27b140d29499a02940ed144558dbc87')
    rows = []
    for arm in ('fold278','slots291'):
        trial_arm = arm=='slots291'
        for i in range(4):
            single = trial_arm and i==0
            n = i+1
            rounds = (144*n+63)//64
            rows.append(dict(arm=arm,positions=n,outputs=64*n,
                             instructions=2563 if single else (4496,5787,7313,8727)[i]+80*trial_arm,
                             waits=85 if single else (111,225,307,389)[i]-4*trial_arm,
                             nops=68 if single else (208 if not i else 32+4*trial_arm),
                             barriers=4 if single else 8,dots=144 if single else 192*n,
                             perm=64 if single else 0,vector_loads=97 if single else 192+16*n+rounds,
                             lds_reads=12 if single else 48*n,lds_writes=2 if single else rounds,
                             swizzle=32*n,stores=32*n))
    for path, data in ((TABLE,[base,trial]),(WORK,rows),(MIX,mixtures(rows))):
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k:str(v) for k,v in row.items()} for row in data],path.name)
    return [base,trial],rows


def rebuild(tmp, work, env, cc, inputs, apply):
    result = compare(*iq.compile_images(tmp,work,env,cc,inputs,apply,FLAG,('slots291',),
                                        common=('-D'+fold.FLAG+'=1',)))
    require(result==recorded(),'Q4_K kernel or branch counts changed')
    print('PASS  single-position path and three fallback paths, four waves per block')


if __name__=='__main__':
    iq.cli(__doc__,recorded,restore,replay,rebuild)
