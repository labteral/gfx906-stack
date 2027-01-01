#!/usr/bin/env python3
"""Check the nine-block IQ2_XXS reader using only pinned sources and synthetic inputs."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import PIN, TOOLS, require, slice_code, unpack
from maya_hip_build import build_env
from maya_iq1_single import BEFORE, COMMON, HEADER, SOURCE
from maya_prepare import TRIALS, inventory, overlay

RESULT = b'65536 masks, 25300 rows, 227700 blocks, 63488 finite scale encodings, 310 guards\n'
FAULT = 'fault323: substituted entry 255\n'


def fault_reader(root):
    """Keep the original reader and ggml table intact in the same executable."""
    header = (root/'maya_signs263.hpp').read_text()
    require(header.count('namespace signs263 {')==1 and header.count('tab4(iq2xxs_grid,')==2,
            'unexpected IQ2 table reads')
    bad = header.replace('namespace signs263 {','namespace fault323 {').replace(
        'tab4(iq2xxs_grid,','tab4(fault_grid323(),')
    (root/'fault323.inc').write_text((TOOLS/'maya_fault323.hpp').read_text()+bad)


def fixture(root, maya, env):
    folder = root/'maya'
    unpack(maya, PIN, folder, env, SOURCE, HEADER)
    raw = (folder/SOURCE).read_bytes()
    common = (folder/HEADER).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==BEFORE and hashlib.sha256(common).hexdigest()==COMMON,
            'unexpected Maya CPU inputs')
    before = inventory(folder)
    spec = TRIALS['signs263']
    overlay(root, spec)
    cpu = (folder/SOURCE).read_text()
    require(cpu.count('#include "maya_signs263.hpp"')==1 and
            'iq1v_check_exact<2304>(GGML_TYPE_IQ2_XXS, probe, 1)' in cpu, 'missing startup check')
    shutil.copyfile(folder/'src/ds4/maya_signs263.hpp',root/'maya_signs263.hpp')
    fault_reader(root)
    (root/'sum.inc').write_text(slice_code(cpu,'IQ_AVX2 inline float hsum_ggml','// IQ2_S / IQ3_S: 32'))
    (root/'table.inc').write_text(slice_code(cpu,'IQ_AVX2 inline __m256i bq(', 'IQ_AVX2 inline __m256i tab8('))
    check = (TOOLS/'maya_iq1_single.cpp').read_text()
    (root/'features.inc').write_text(slice_code(check,'__attribute__((target("xsave")))','#endif'))
    overlay(root, spec, reverse=True)
    require(inventory(folder)==before, 'IQ2 reversal failed')
    (root/'ggml-common.h').write_bytes(common)
    for name in ('maya_signs263.cpp','maya_iq1_single_emu.hpp'):
        shutil.copyfile(TOOLS/name,root/name)


def instrument(root):
    """Reuse the existing row counters in a disposable host executable only."""
    folder = root/'maya'
    spec = TRIALS['signs263']
    before = inventory(folder)
    overlay(root, spec)
    cpu = (folder/SOURCE).read_text()
    point = '            const int mode = down263();'
    require(cpu.count(point)==1,'missing IQ2 dispatch')
    # Keep down263 and its exactness test in place for the fault case. The
    # bypass is a separate process proving that unguarded results do change.
    include = '#include "maya_signs263.hpp"'
    require(cpu.count(include)==1 and cpu.count('signs263::rows(')==2,'unexpected IQ2 probe or dispatch')
    probe = cpu.replace(include,include+'\n#include "fault323.inc"').replace(
        'signs263::rows(', '(std::getenv("DS4_TEST_FAULT323") ? fault323::rows : signs263::rows)(')
    dispatch = point.replace('down263()', 'std::getenv("DS4_TEST_BYPASS323") ? 1 : down263()')
    probe = 'void iq1_record(int, int);\n'+probe.replace(point,dispatch+'\n            if (mode) ::iq1_record(9, r1-r0);')
    (root/'iq_signs_instrumented.cpp').write_text(probe)
    shutil.copyfile(folder/'src/ds4/maya_signs263.hpp',root/'maya_signs263.hpp')
    fault_reader(root)
    overlay(root, spec, reverse=True)
    require(inventory(folder)==before,'IQ2 probe left source changes')
    return cpu


def check_fault(root, run, stock, baseline):
    path = root/'fault323.bin'
    lines, ref = baseline
    opts = {**stock, 'DS4_TEST_SIGNS263':'1', 'DS4_TEST_FAULT323':'1'}
    # The snapshot has 129 slots of IQ1_S followed by 129 of IQ2_XXS.
    # Each batch writes all projections before its Q8_K activation bytes.
    for bypass in (True, False):
        env = dict(opts, DS4_TEST_BYPASS323='1') if bypass else opts
        actual = run([root/'build/iq-signs',path],env,FAULT).splitlines()
        data = path.read_bytes()
        path.unlink()
        expected = lines[2][:-1]+('184320' if bypass else '0')
        require(actual==[*lines[:2],expected] and len(data)==len(ref),'fault323 dispatch')
        if not bypass:
            require(data==ref,'fault323 fallback changed output')
            continue
        offset = len(ref)//2
        require(data[:offset]==ref[:offset],'fault323 changed IQ1_S')
        # The first singleton has a zero input. The mixed batch has sizes
        # 1, 2, 3, 1. Its last slot is the only nonzero singleton.
        for slots,changed in ((4,{1,2,3}),(7,{6}),(32,set()))*3:
            for slot in range(slots):
                end = offset + 5120*4
                require((data[offset:end]!=ref[offset:end])==(slot in changed),
                        'fault323 projection coverage')
                offset = end
            stop = end + slots*9*292
            require(data[end:stop]==ref[end:stop],'fault323 changed Q8_K')
            offset = stop
        require(offset==len(data),'fault323 snapshot layout')


def linked(root, run, settings):
    native = platform.machine().lower() in ('x86_64','amd64')
    spec = TRIALS['signs263']
    stock = {**settings, **dict(spec.extra), spec.switch:'0'}
    other = TRIALS['iq2v263'].switch
    path = root/'iq2.bin'
    baseline = None
    for name in ('stock','disabled','iq2v263','signs263','both'):
        binary = 'iq-check' if name=='stock' else 'iq-signs'
        paired = name in ('signs263','both')
        upstream = name in ('iq2v263','both')
        mode = (1 if paired else 2) if native and paired!=upstream else 0
        env = {**stock, spec.switch:str(int(paired)), other:str(int(upstream))}
        lines = run([root/'build'/binary,path],env,f'ds4: signs263 mode={mode}\n' if mode else '').splitlines()
        data = path.read_bytes()
        path.unlink()
        require(len(lines)==3 and len(data)==258*(5120*4+9*292),'incomplete IQ2 snapshot')
        if baseline is None:
            require(lines[2] in ('dispatch,0,0,0','dispatch,1,0,0'),'invalid IQ2 reference')
            baseline = lines,data
        original,ref = baseline
        # Both schedulers run 4+2 singleton groups at each worker count.
        expected = 2*6*3*5120 if mode else 0
        require(lines[:2]==original[:2] and lines[2]==original[2][:-1]+str(expected),
                'incomplete IQ2 selection '+name)
        require(data==ref,'different CPU projections or Q8_K activations '+name)
    if native:
        check_fault(root, run, stock, baseline)
        print('PASS  fault323 unguarded IQ2 changed, guarded fallback matched',file=sys.stderr)
    label = 'AVX2, both readers 184320 rows each' if native else 'non-x86 fallback only'
    print('PASS  signs263',label,'queue',settings['DS4_LANE_XQ'],len(data),'bytes per path',file=sys.stderr)


def check(root, args):
    env = build_env(root)
    env['GIT_CEILING_DIRECTORIES'] = str(root)
    fixture(root, args.maya, env)
    def run(cmd):
        return sp.run(cmd, env=env, cwd=root, capture_output=True, timeout=180)
    flags = ['-std=c++20','-O3','-ffp-contract=off','-fno-fast-math']
    src = 'maya_signs263.cpp'
    for command in args.cross:
        proc = run([*shlex.split(command), *flags, '-march=broadwell', '-c', src, '-o', 'cross.o'])
        require(proc.returncode==0, proc.stderr.decode()[-1500:])
        (root/'cross.o').unlink()
        print('PASS  Broadwell compile only', command)
    if args.sanitize:
        flags += ['-O1','-fno-omit-frame-pointer','-fsanitize=address,undefined','-fno-sanitize-recover=all']
    compiler = shlex.split(os.environ.get('CXX','c++'))
    for mode in ('emulated','native'):
        if mode=='native' and platform.machine().lower() not in ('x86_64','amd64'):
            require(not args.require_native,'need native AVX2, FMA and F16C')
            break
        opts = ['-DMAYA_EMULATE'] if mode=='emulated' else []
        proc = run([*compiler,*flags,*opts,src,'-o',mode])
        require(proc.returncode==0,proc.stderr.decode()[-2000:])
        proc = run([root/mode])
        if mode=='native' and proc.returncode==77 and not args.require_native:
            print('SKIP  host lacks AVX2, FMA or F16C')
            break
        require(proc.returncode==0 and proc.stdout==RESULT and proc.stderr==FAULT.encode(),
                'IQ2 mismatch '+proc.stderr.decode()[-1000:])
        print('PASS  signs263',mode,RESULT.decode().strip())
        print('PASS  fault323 substitution detected in all 576 signed positions and two controls matched')
        if mode=='emulated':
            print('PASS  1821600 intermediate int32 lanes matched the scalar calculation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path,required=True,help='local Maya Git repository')
    parser.add_argument('--require-native',action='store_true')
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--cross',action='append',default=[],metavar='CXX')
    opt = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='maya-signs-') as name:
        check(Path(name).resolve(),opt)
