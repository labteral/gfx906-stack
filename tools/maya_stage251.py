#!/usr/bin/env python3
"""Model two Linux IQ1_S loops from Maya's full translation unit, without executing it."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_linux as linux
from maya_prepare import inventory, require

ARMS = ('block', 'pair248', 'early_only', 'shuffle_only', 'stage251')
SHARED_ARMS = ('block','stage251','share253')
INDEX_ARMS = ('block','stage251','index259')
LOADS = {
    'high64': dict(vmovsd=16, vmovhps=16),
    'gather64': dict(vpgatherdq=8),
    'blend64': dict(vbroadcastsd=32, vpblendd=24),
    'mixed64': dict(vbroadcastsd=16, vpblendd=12, vmovq=16, vpunpcklqdq=8),
}
FIELDS = ('arm', 'object_sha256', 'loops_sha256', 'index_insns', 'bridge_insns', 'dot_insns',
          'dot_uops', 'dot_loads', 'dot_stores', 'dot_vpermd', 'dot_vpshufb', 'dot_cycles20',
          'noalias9', 'ordered9', 'noalias20', 'ordered20')


def function(asm, paired):
    key = '7pair2484rowsILb1E' if paired else '18own_rowsE'
    found = re.findall(r'^_ZN\w*' + key + r'\w*:[^\n]*\n(.*?)^\.Lfunc_end\d+:', asm, re.M | re.S)
    require(len(found) == 1, 'expected one fused reader')
    return found[0]


def blocks(body):
    result = {}
    for tag, text in re.findall(r'^(\.LBB\d+_\d+):(.*?)(?=^\.LBB|\Z)', body, re.M | re.S):
        require(tag not in result, 'duplicate basic block')
        code = [line.partition('#')[0].strip() for line in text.splitlines()]
        result[tag] = [line for line in code if line and not line.startswith('.')]
    return result


def opcodes(code):
    return Counter(x.split()[0] for x in code)


def extract(body, arm):
    """Trace one index pass and the actually taken fused path of the dot product."""
    b = blocks(body)
    labels = list(b)
    gathered = arm == 'gather64'
    matches = [t for t, code in b.items() if opcodes(code)['vpsignb'] == 8
               and opcodes(code)['movzwl'] == (0 if gathered else 32)]
    require(len(matches) == 1, 'ambiguous dot loop')
    dot_tag = matches[0]
    j = labels.index(dot_tag)
    prior = [t for t in labels[:j] if opcodes(b[t])['vpmovzxbw'] == 2 and opcodes(b[t])['vpmullw'] == 2]
    require(prior, 'missing index loop')
    index_tag = prior[-1]
    loop = b[index_tag]
    i = loop.index('jne\t' + index_tag) + 1
    index, bridge = loop[:i], loop[i:]
    direct = arm == 'index259' or arm in LOADS
    if direct:
        counts = opcodes(index)
        require(counts['vbroadcasti128']==1 and counts['vpsrlw']==counts['vpermq']==0 and
                counts['vpand']==counts['vpor']==2, 'unexpected direct high fields')
    require(len(index) == (17 if direct else 20) and len(bridge) == 5 + gathered and opcodes(index)['vpshufb'] == 2 and
            sum(x.startswith('vmovdqa\t%ymm') and x.endswith(')') for x in index) == 2 and
            sorted(x.split()[1] for x in index if x.startswith('addq')) == ['$50,', '$64,'],
            'unexpected index pass')
    dot = b[dot_tag]
    if arm == 'block':
        # The compiler branches to one scalar FMA, then falls through to the
        # shared loop tail. The other branch has separately rounded arithmetic.
        require(j >= 3 and labels[j-3] == index_tag and bridge[-1] == 'jmp\t' + dot_tag and
                len(b[labels[j-2]]) == 1 and b[labels[j-2]][0].startswith('vfmadd231ss\t') and
                len(b[labels[j-1]]) == 5 and b[labels[j-1]][-1].startswith('je\t'), 'control flow')
        n = dot.index('jne\t' + labels[j-2])
        require(dot[n-1].startswith('testb\t$1,'), 'unexpected correction predicate')
        dot = dot[:n+1] + b[labels[j-2]] + b[labels[j-1]]
    else:
        require((direct or arm in ARMS) and j and labels[j-1] == index_tag, 'paired control flow')
        dot = dot[:dot.index('jne\t' + dot_tag)+1]
    counts = opcodes(dot)
    base = arm == 'block'
    shuffle = direct or arm in ('shuffle_only', 'stage251')
    early = direct or arm in ('early_only', 'stage251')
    expected = dict(vpsignb=8, vpmaddubsw=8, vpsignw=1,
                    vpmaddwd=9 if base else 2, vpermd=0 if base or shuffle else 4,
                    vpshufb=int(shuffle), vcvtph2ps=1, jne=1, je=int(base))
    expected.update(dict.fromkeys(('vmovq','vpunpcklqdq','vmovsd','vmovhps','vpgatherdq','vbroadcastsd','vpblendd'), 0))
    expected.update(LOADS.get(arm, dict(vmovq=32, vpunpcklqdq=16)))
    require(all(counts[k] == v for k, v in expected.items()) and
            sorted(x.split()[1] for x in dot if x.startswith('addq')) ==
            (['$16,', '$292,', '$50,'] if base else ['$288,', '$50,', '$64,']), 'unexpected dot pass')
    fma = [x.split()[0][-2:] for x in dot if x.startswith('vfmadd')]
    require(fma == (['ss', 'ps'] if early else ['ps', 'ss']), 'wrong FMA order')
    jumps = [x.split()[0] for x in index+bridge+dot if x.startswith(('j', 'call', 'ret'))]
    require(jumps == (['jne', 'jmp', 'jne', 'je'] if base else ['jne', 'jne']), 'extra branch')
    return index, bridge, dot


def normalized(parts, asm):
    # The function number changes when another specialization precedes own_rows.
    code = '\n'.join(x for part in parts for x in part)
    for label in sorted(set(re.findall(r'\.LCPI\d+_\d+', code))):
        data, = re.findall('^' + re.escape(label) + r':\n((?:\t\.(?:short|zero|long|byte|quad)\t[^\n]*\n)+)', asm, re.M)
        code += '\n' + label + ' ' + '|'.join(line.split('#')[0].strip() for line in data.splitlines())
    return re.sub(r'\.(LBB|LCPI)[0-9]+_', r'.\1_', code)


def mca(exe, env, code, iterations=1, ordered=False):
    proc = sp.run([exe, '-mtriple=x86_64-linux-gnu', '-mcpu=broadwell', '-json',
                   '-iterations=' + str(iterations), '-noalias=' + str(not ordered).lower()],
                  input='\n'.join(code)+'\n', text=True, capture_output=True, check=True, env=env)
    require(not proc.stderr, proc.stderr[:250])
    region, = json.loads(proc.stdout)['CodeRegions']
    s = region['SummaryView']
    insns = region['InstructionInfoView']['InstructionList']
    require(len(insns) == len(code) and s['Instructions'] == iterations * len(code)
            and s['TotaluOps'] % iterations == 0, 'incorrect simulation extent')
    return (s['TotalCycles'], s['TotaluOps']//iterations,
            sum(x['mayLoad'] for x in insns), sum(x['mayStore'] for x in insns))


def measure(arm, obj, parts, text, exe, env):
    index, bridge, dot = parts
    cycles, uops, loads, stores = mca(exe, env, dot, iterations=20)
    require(stores == int(arm == 'pair248'), 'unexpected stack traffic')
    counts = opcodes(dot)
    costs = [mca(exe, env, index*n + bridge + dot*n, ordered=alias)[0]
             for n in (9, 20) for alias in (False, True)]
    return (arm, linux.digest(obj), hashlib.sha256(normalized(parts, text).encode()).hexdigest(),
            len(index), len(bridge), len(dot), uops, loads, stores,
            counts['vpermd'], counts['vpshufb'], cycles, *costs)


def grid_loads(src, arm):
    """Compile-only substitutions. Keep groups 0,1,4,5 and 2,3,6,7 in that order."""
    i = src.index('                const __m256i lo=')
    j = src.index('                const __m256i scales=', i)
    require(src[i:j].count('iq1s_grid[') == 8, 'unexpected grid lookup')
    if arm == 'gather64':
        return src[:i] + """                const __m128i raw=_mm_load_si128(reinterpret_cast<const __m128i*>(p));
                const __m128i word=_mm_shuffle_epi32(raw,0xd8);
                const __m128i a0=_mm_cvtepu16_epi32(word);
                const __m128i a1=_mm_cvtepu16_epi32(_mm_srli_si128(word,8));
                const __m256i lo=_mm256_i32gather_epi64((const long long*)iq1s_grid,a0,8);
                const __m256i hi=_mm256_i32gather_epi64((const long long*)iq1s_grid,a1,8);
""" + src[j:]
    if arm == 'high64':
        helper = """IQ_F16C inline __m128i half279(const uint16_t* p) {
    const __m128i first = _mm_cvtsi64_si128(iq1s_grid[p[0]]);
    __m128i r;
    __asm__("vmovhps %1, %2, %0" : "=x"(r) : "m"(iq1s_grid[p[1]]), "x"(first));
    return r;
}
IQ_F16C inline __m256i group279(const uint16_t* p) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(half279(p)),half279(p+4),1);
}
"""
    else:
        require(arm in ('blend64', 'mixed64'), 'unknown load probe')
        helper = 'IQ_F16C inline __m256i group279(const uint16_t* p) {\n'
        for n, offset in enumerate((0,1,4,5)):
            helper += f'    __m256i x{n}=_mm256_set1_epi64x(iq1s_grid[p[{offset}]]);\n'
            helper += f'    __asm__("" : "+x"(x{n}));\n'
        if arm == 'mixed64':
            j = src.index('                const __m256i hi=', i)
            helper += """    __m256i l=_mm256_blend_epi32(x0,x2,0xf0), h=_mm256_blend_epi32(x1,x3,0xf0);
    return _mm256_blend_epi32(l,h,0xcc);
}
"""
        else:
            helper += """    __m256i l=_mm256_blend_epi32(x0,x1,0xcc), h=_mm256_blend_epi32(x2,x3,0xcc);
    return _mm256_blend_epi32(l,h,0xf0);
}
"""
    lookup = '                const __m256i lo=group279(p);\n'
    if arm != 'mixed64':
        lookup += '                const __m256i hi=group279(p+2);\n'
    k = src.index('inline constexpr int max_blocks')
    require(k < i, 'helper placement')
    return src[:k] + helper + '\n' + src[k:i] + lookup + src[j:]


def ablation(src, arm):
    """Remove just one change from the final reader for compile-only comparisons."""
    if arm in LOADS:
        return grid_loads(src, arm)
    if arm == 'early_only':
        start = src.index('#if !defined(MAYA_EMULATE)')
        end = src.index('#endif\n', start) + len('#endif\n')
        require(src.count('__asm__') == 1 and '__asm__' in src[start:end], 'scale constraint')
        return src[:start] + src[end:]
    if arm == 'shuffle_only':
        ps = src[src.index('            __m128i ps='):src.index('            const __m256i pos=')]
        delta = next(x for x in src.splitlines(keepends=True) if 'delta=Fa ?' in x)
        acc = next(x for x in src.splitlines(keepends=True) if 'acc=_mm256_fmadd_ps(' in x)
        require(len(ps.splitlines()) == 5 and src.count(delta) == src.count(acc) == 1, 'correction')
        return src.replace(ps, '').replace(delta, '').replace(acc, ps + acc + delta)
    require(arm in ARMS or arm=='index259', 'unknown reader')
    return src


def run(root, opt):
    cc, env = linux.seed(root, opt)
    mca_exe = cc.with_name('llvm-mca')
    unit = linux.units()[7]
    require(unit['source'] == 'maya/src/ds4/ds4_iq_cpu.cpp', 'wrong translation unit')
    source = root / 'maya'
    base = inventory(source)
    output = []
    arms = INDEX_ARMS if opt.index259 else SHARED_ARMS if opt.share253 else ARMS
    if opt.loads279:
        arms = (*INDEX_ARMS, *LOADS)
    for arm in arms:
        mode = 'stage251' if arm in ('early_only', 'shuffle_only') else arm
        if arm in LOADS:
            mode = 'index259'
        schedule = 'stage251' if arm=='share253' else arm
        if mode != 'block':
            trial = linux.TRIALS[mode]
            linux.overlay(root, trial)
            header = source / 'src/ds4' / trial.include
            src = header.read_text()
            header.write_text(ablation(src, schedule))
        asm, obj = (linux.compile_one(root, env, cc, unit, 7, mode, assembly=flag)
                    for flag in (True, False))
        rebuilt = root / (arm + '-assembled.o')
        sp.run([cc, '--target=x86_64-linux-gnu', '-march=broadwell', '-fPIC',
                '-c', asm, '-o', rebuilt], cwd=root, env=env, check=True)
        require(rebuilt.read_bytes() == obj.read_bytes(), 'assembled and compiled objects differ')
        text = asm.read_text()
        stock = extract(function(text, False), 'block')
        if arm == 'block':
            reference = normalized(stock, text)
            parts = stock
        else:
            require(normalized(stock, text) == reference, 'baseline loop changed')
            parts = extract(function(text, True), schedule)
            if arm=='stage251':
                paired_dot = normalized(parts[1:], text)
            if arm=='index259':
                require(normalized(parts[1:], text)==paired_dot, 'bridge or dot loop changed')
            header.write_text(src)
            linux.overlay(root, trial, reverse=True)
        require(inventory(source) == base, 'source reversal')
        output.append(measure(arm, obj, parts, text, mca_exe, env))
        for file in (asm, obj):
            file.unlink()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('maya', 'llama', 'inputs', 'link-inputs'):
        parser.add_argument('--' + name, type=Path, required=name != 'link-inputs')
    parser.add_argument('--clang', default='clang++')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--share253', action='store_true', help='compare the local and shared reader loops')
    group.add_argument('--index259', action='store_true', help='compare both index passes with the same dot loop')
    group.add_argument('--loads279', action='store_true', help='compare four alternative grid loads after index259')
    parser.set_defaults(isolated='stage251')
    with tempfile.TemporaryDirectory(prefix='maya-stage251-') as tmp:
        rows = run(Path(tmp).resolve(), parser.parse_args())
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(FIELDS)
    out.writerows(rows)


if __name__ == '__main__':
    main()
