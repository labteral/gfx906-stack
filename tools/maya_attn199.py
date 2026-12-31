#!/usr/bin/env python3
"""Check sparse-attention BF16 reads and the exact gfx906 dot-product dependency chain."""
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
from maya_route190 import SOURCE

PATCH = TOOLS/'maya-attn199.patch'
FLAG = 'DS4_TEST_ATTN199'
ACCESS = ([(0,16),(14,16),(30,2)], [(0,16),(16,16)])


def dot(asm, trial, heads=1):
    # Follow the lane's 16 query registers and the offset of every BF16,
    # including the overlapping halfword in the original second vector.
    body = [line.partition('//')[0].strip() for line in asm.splitlines()]
    pos = next(i for i,row in enumerate(body) if row.startswith('flat_load_dwordx4 '))
    query = {}
    bases = set()
    for row in body[:pos]:
        if m := re.fullmatch(r'global_load_dwordx4 v\[(\d+):(\d+)\], (v\d+, s\[\d+:\d+\])(?: offset:(\d+))?',row):
            start,end = int(m[1]),int(m[2])
            offset = int(m[4] or 0)
            require(end==start+3 and offset%16==0,'query read')
            bases.add(m[3])
            for i in range(4):
                query['v'+str(start+i)] = offset//4+i
    expected = [512*h+i for h in range(heads) for i in range(16)]
    require(len(bases)==1 and sorted(query.values()) == expected, 'query layout')
    sources, halves, keys, loads = set(),{},{},[]
    products = [[] for _ in range(heads)]
    acc = [None]*heads
    ready = False
    for pc,row in enumerate(body[pos:],pos):
        if row.startswith('ds_swizzle_b32 '):
            for h,reg in enumerate(acc):
                first = body[pc+h]
                require(first.startswith('ds_swizzle_b32 ') and 'SWAP,16' in first and
                        ', '+str(reg)+' ' in first, 'first reduction operand')
            break
        if m := re.fullmatch(r'flat_load_dwordx4 v\[(\d+):(\d+)\], (v\[\d+:\d+\])(?: offset:(\d+))?',row):
            start,end = int(m[1]),int(m[2])
            offset = int(m[4] or 0)
            require(not ready and end==start+3, 'vector read')
            loads.append((offset,16))
            sources.add(m[3])
            for i in range(4):
                halves['v'+str(start+i)] = (offset//2+2*i,offset//2+2*i+1)
        elif m := re.fullmatch(r'flat_load_ushort (v\d+), (v\[\d+:\d+\]) offset:(\d+)',row):
            require(not ready,'late read')
            loads.append((int(m[3]),2))
            sources.add(m[2])
            halves[m[1]] = (int(m[3])//2,None)
        elif row == 's_waitcnt vmcnt(0) lgkmcnt(0)':
            ready = True
        elif m := re.fullmatch(r'(v_lshlrev_b32_e32|v_and_b32_e32) (v\d+), (16|0xffff0000), (v\d+)',row):
            high = m[1]=='v_and_b32_e32'
            require(ready and high==(m[3]=='0xffff0000') and m[2] not in query and m[2] not in acc,'BF16 unpack')
            keys[m[2]] = halves[m[4]][int(high)]
            halves.pop(m[2],None)
        elif m := re.fullmatch(r'(v_fma_f32|v_fmac_f32_e32) (v\d+), (v\d+), (v\d+)(, 0)?',row):
            h,i = divmod(query[m[3]],512)
            require(ready and m[2] not in query and
                    ((acc[h] is None and m[2] not in acc and m[1]=='v_fma_f32' and m[5]) or
                     (acc[h]==m[2] and m[1]=='v_fmac_f32_e32' and not m[5])), 'accumulator order')
            acc[h] = m[2]
            products[h].append((i,keys[m[4]]))
            keys.pop(m[2],None)
            halves.pop(m[2],None)
        else:
            raise ValueError('unexpected dot instruction '+row)
    else:
        raise ValueError('missing reduction')
    require(len(sources)==1 and loads==ACCESS[trial] and not query.keys() & halves.keys(), 'key read layout')
    require(all(p==[(i,i) for i in range(16)] for p in products), 'dot operands or order changed')
    return loads


def surrounding_code(asm, record):
    """Compare code outside the BF16 loop, including branches into earlier tiles."""
    ops, words, index = [], [], {}
    image = bytearray()
    for row in asm.splitlines():
        if '//' not in row:
            continue
        op, encoded = row.split('//', 1)
        addr, raw = encoded.split(':', 1)
        pc = int(addr, 16)
        if not index:
            base = pc
        require(pc == base + len(image), 'incomplete instruction range')
        index[pc] = len(ops)
        ops.append(op.strip())
        words.append(tuple(int(x, 16) for x in raw.partition('<')[0].split()))
        for word in words[-1]:
            image.extend(word.to_bytes(4, 'little'))
    require(len(image) == record['text_bytes'] and hashlib.sha256(image).hexdigest() == record['sha256'],
            'disassembly does not cover the linked kernel')
    start = next(i for i, op in enumerate(ops) if op.startswith('flat_load_dwordx4 '))
    end = next(i for i, op in enumerate(ops) if op.startswith('ds_swizzle_b32 '))
    # The allocator moves the key address and the first shuffle to different registers.
    # Require the same address inputs and the same ordered pair (lane sum, shuffled sum).
    load = re.fullmatch(r'flat_load_dwordx4 v\[\d+:\d+\], v\[(\d+):(\d+)\]', ops[start])
    require(start >= 2 and load and int(load[2]) == int(load[1])+1, 'key address')
    address = []
    for j, op in enumerate(('v_add_co_u32_e64', 'v_addc_co_u32_e64')):
        prefix = op+' v'+load[j+1]+', '
        require(ops[start-2+j].startswith(prefix), 'key pointer calculation')
        address.append(ops[start-2+j][len(prefix):])
    swap = re.fullmatch(r'ds_swizzle_b32 (v\d+), (v\d+) offset:swizzle\(SWAP,16\)', ops[end])
    require(swap and swap[1] != swap[2] and ops[end+1] == 's_waitcnt lgkmcnt(0)', 'first shuffle')
    add = re.fullmatch(r'v_add_f32_e32 (v\d+), '+swap[2]+', '+swap[1], ops[end+2])
    require(add, 'first reduction order')

    def location(i):
        require(i <= start-2 or i >= end+3, 'jump inside the changed loop body')
        return ('before', i) if i <= start-2 else ('after', i-end)

    code = []
    jumps = 0
    for pc, i in index.items():
        if start-2 <= i < end+3:
            continue
        if match := re.fullmatch(r'(s_(?:cbranch_\w+|branch)) (-?\d+)', ops[i]):
            delta = int(match[2]) & 0xffff
            require(len(words[i]) == 1 and words[i][0] & 0xffff == delta, 'branch encoding')
            # SOPP relative targets count dwords from the next instruction.
            dest = pc + 4 + 4 * (delta if delta < 32768 else delta-65536)
            require(dest in index, 'branch target')
            code.append((location(i), words[i][0] >> 16, location(index[dest])))
            jumps += 1
        else:
            code.append((location(i), words[i]))
    return address, add[1], jumps, len(ops)-end-3, code


def verify_loops(tool,paths,a,b):
    changed = {name for name in a if 'sparse_attn_kernel' in name}
    flags = {re.search(r'ILb(\d)ELi0ELb(\d)E',name).groups() for name in changed}
    require(len(changed)==3 and flags=={('0','0'),('1','0'),('1','1')},'sparse attention coverage')
    for name in sorted(changed):
        before,after = a[name],b[name]
        require(before['sha256']!=after['sha256'] and
                before['text_bytes']==after['text_bytes']+4 and
                all(before[k]==after[k] for k in before if k not in ('sha256','text_bytes')),
                'unexpected kernel resources or size')
        require(not any(after[k] for k in ('private_segment_fixed_size','sgpr_spill_count','vgpr_spill_count')),
                'attention scratch or spills')
        bodies = []
        for trial,path in enumerate(paths):
            asm = tool('llvm-objdump','-d','--disassemble-symbols='+name,path)
            dot(asm,trial)
            bodies.append(surrounding_code(asm, (before,after)[trial]))
        require(bodies[0] == bodies[1], 'changed attention code outside the BF16 loop')
        print(name[26:61],before['text_bytes'],after['text_bytes'],after['vgpr_count'],after['sgpr_count'],
              '16 ordered FP32 products, %d branches, %d instructions after the first add' % bodies[0][2:4],
              file=sys.stderr)
    return changed


def simulate(tmp,maya,sanitize):
    src = tmp/SOURCE
    src.parent.mkdir(parents=True)
    before = blob(maya,SOURCE)
    src.write_bytes(before)
    apply = ['git','apply','--no-index','--whitespace=error-all']
    sp.run([*apply,PATCH],cwd=tmp,check=True)
    after = src.read_bytes()
    sp.run([*apply,'--reverse',PATCH],cwd=tmp,check=True)
    require(before!=after and src.read_bytes()==before,'patch reversal')
    cxx = shlex.split(os.environ.get('CXX','clang++'))
    left = '                const uint16_t* rr = rows[jj];'
    right = '                s = warp_sum(s);'
    def fragment(code,flags):
        text = code.decode()
        require(text.count(left)==1,'ambiguous attention loop')
        start = text.index(left)+len(left)
        body = text[start:text.index(right,start)]
        return sp.check_output([*cxx,'-std=c++20','-E','-P','-x','c++',*flags,'-'],
                               input=body,cwd=tmp,text=True).strip()
    hip,gpu,on = '-DMAYA_USE_HIP=1','-D__gfx906__=1','-D'+FLAG+'=1'
    for flags in ([hip,gpu],[hip,gpu,'-D'+FLAG+'=0'],[hip,on],[gpu,on],[on]):
        require(fragment(before,flags)==fragment(after,flags),'inactive lane changed')
    trial = fragment(after,[hip,gpu,on])
    require(trial.count('__builtin_memcpy')==1 and 'bits[8]' in trial,'missing lane load')
    (tmp/'lane.inc').write_text(trial.replace('#pragma unroll','')+'\n')
    flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
             '-fno-omit-frame-pointer'] if sanitize else ['-O3']
    sp.run([*cxx,'-std=c++20','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off',
            *flags,'-I',tmp,TOOLS/'maya_attn199.cpp','-o',tmp/'check'],cwd=tmp,check=True)
    sp.run([tmp/'check'],cwd=tmp,check=True)


def surrounding_test():
    # Mock objdump rows. A one-dword insertion moves the back edge but not its target.
    def fixture(extra=False, jump=0, reverse=False, output=0x1234):
        body = [('v_add_co_u32_e64 v50, s[2:3], v1, v2', 1),
                ('v_addc_co_u32_e64 v51, s[2:3], 0, v3, s[2:3]', 2),
                ('flat_load_dwordx4 v[20:23], v[50:51]', 3)]
        if extra:
            body.append(('s_nop 0', 4))
        body.extend([('ds_swizzle_b32 v32, v31 offset:swizzle(SWAP,16)', 5),
                     ('s_waitcnt lgkmcnt(0)', 6),
                     ('v_add_f32_e32 v31, '+('v32, v31' if reverse else 'v31, v32'), 7),
                     ('v_mul_f32_e32 v10, v11, v12', output)])
        delta = (jump-len(body)-1) & 0xffff
        body.append((f's_branch {delta}', 0xbf820000 | delta))
        asm = '\n'.join(f'{op} // {4*i:012X}: {word:08X}' for i,(op,word) in enumerate(body))
        image = b''.join(word.to_bytes(4, 'little') for _,word in body)
        return surrounding_code(asm, dict(text_bytes=len(image), sha256=hashlib.sha256(image).hexdigest()))

    ref = fixture()
    require(ref == fixture(extra=True), 'relocated branch')
    require(ref != fixture(jump=6) and ref != fixture(output=0x1235), 'changed destination or arithmetic')
    for opts in (dict(jump=2), dict(reverse=True)):
        try:
            fixture(**opts)
        except ValueError:
            continue
        raise ValueError('accepted invalid branch or first addition')


def self_test():
    surrounding_test()
    # A reduced instruction fixture checks the dependency audit without LLVM.
    code = [f'global_load_dwordx4 v[{r}:{r+3}], v60, s[0:1] offset:{r*4}' for r in range(0,16,4)]
    code += ['flat_load_dwordx4 v[20:23], v[50:51]',
             'flat_load_dwordx4 v[24:27], v[50:51] offset:16',
             's_waitcnt vmcnt(0) lgkmcnt(0)']
    for i in range(16):
        op = 'v_and_b32_e32 v30, 0xffff0000' if i%2 else 'v_lshlrev_b32_e32 v30, 16'
        code.append(f'{op}, v{20+i//2}')
        code.append(f'v_fmac_f32_e32 v31, v{i}, v30' if i else 'v_fma_f32 v31, v0, v30, 0')
    code.append('ds_swizzle_b32 v32, v31 offset:swizzle(SWAP,16)')
    asm = '\n'.join(code)
    dot(asm,True)
    for old,new in (('v1, v30','v2, v30'), ('v[50:51] offset:16','v[50:51] offset:14'),
                    ('v30, 16, v27','v30, 16, v25'),('s_waitcnt vmcnt(0) lgkmcnt(0)','s_waitcnt vmcnt(1)')):
        try:
            dot(asm.replace(old,new),True)
        except ValueError:
            continue
        raise ValueError('accepted incorrect attention code')
    from maya_stages import DATA, STAGES, samples
    for task,count,share in (('a1',852,14.21),('b1',1368,14.12)):
        stage = STAGES.index('kv')
        data = [v for *_,v in samples(DATA/f'maya-stages-114-{task}-solo.csv')]
        actual = sum(v[stage] for v in data)*100/sum(map(sum,data))
        require(len(data)==count and round(actual,2)==share,'historical stage share')
    print('PASS  ordered HIP operands, branch targets, post-reduction code and two historical intervals')


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path)
    parser.add_argument('--sanitize',action='store_true')
    args = parser.parse_args()
    self_test()
    if not args.maya:
        if args.sanitize:
            parser.error('--sanitize requires --maya')
        return
    with tempfile.TemporaryDirectory() as folder:
        simulate(Path(folder),args.maya,args.sanitize)


if __name__ == '__main__':
    main()
