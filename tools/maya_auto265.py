"""Verify the automatic IQ2_XXS pilot with real Maya and ggml CPU code."""
import platform
import re
import shutil
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_cpu_offline import require
import maya_cap268 as cap
from maya_iq1_single import SOURCE
from maya_prepare import AUTO265, TRIALS, inventory, overlay
from maya_startup155 import automatic


def instrument(root):
    folder = root/'maya'
    spec = TRIALS['signs265']
    before = inventory(folder)
    overlay(root,spec)
    try:
        src = (folder/SOURCE).read_text()
        hook = '        const int mode = down265();'
        require(src.count(hook)==1,'missing automatic down selector')
        probe = src.replace(hook,hook+'\n        if (mode) ::iq1_record(9, r1-r0);')
        (root/'iq_choice_instrumented.cpp').write_text('void iq1_record(int, int);\n'+probe)
        header = folder/'src/ds4/maya_signs263.hpp'
        dest = root/header.name
        if dest.exists():
            require(header.read_bytes()==dest.read_bytes(),'different IQ2 headers')
        else:
            shutil.copyfile(header,dest)
    finally:
        overlay(root,spec,reverse=True)
    require(before==inventory(folder),'automatic IQ2 reversal failed')


def cases():
    pilot = TRIALS['signs265']
    ctrl = pilot.settings('control')
    yield 'iq-check',{},None
    yield 'iq-choice',ctrl,0
    for name,mode in AUTO265.items():
        yield 'iq-choice',TRIALS[name].settings('trial'),mode
    # Invalid or conflicting settings must leave dispatch alone. The fixed
    # AVX2 override used for the earlier reader tests must not be inherited.
    paired = pilot.settings('trial')
    for override in (dict(DS4_TEST_AUDIT265='0'),dict(DS4_TEST_WIDTH265='1'),
                     dict(DS4_TEST_SIGNS265='01'),dict(DS4_IQ_OWN='1'),dict(DS4_IQ1S_ROWS='0')):
        yield 'iq-choice',{**paired,**override},None


def verify(lines,err,data,mode,*,capped=False):
    err = cap.audit(err,capped)
    require(not capped or mode is not None,'expected a selected IQ2 test')
    if mode is None:
        require(not err,'unexpected automatic IQ2 marker')
    else:
        require(len(err)==1,'missing or duplicate automatic IQ2 marker')
        paths = automatic(err[0],mode)
        if capped:
            cap.readers(*paths)
    count = 2*6*3*5120 if mode else 0
    require(len(lines)==3 and re.fullmatch(rf'dispatch,[01],0,{count}',lines[2]),
            'unexpected number of selected rows')
    require(len(data)==258*(5120*4+9*292),'incomplete automatic IQ2 snapshot')
    return lines[:2],data


def linked(root,env,settings,*,compare_avx2=False):
    native = platform.machine().lower() in ('x86_64','amd64')
    path = root/'choice265.bin'
    baseline = None
    tests = 0
    require(cap.KEY not in env,'inherited IQ selector limit')
    checks = [(target,opts,mode,False) for target,opts,mode in cases()]
    if native and compare_avx2:
        checks.extend((target,{**opts,cap.KEY:'1'},mode,True) for target,opts,mode in cases() if mode is not None)
    for target,opts,mode,capped in checks:
        p = sp.run([root/'build'/target,path],cwd=root,env={**env,**settings,**opts},
                   text=True,capture_output=True,timeout=180)
        require(p.returncode==0,'automatic IQ2 CPU executable failed')
        actual = verify(p.stdout.splitlines(),p.stderr.splitlines(),path.read_bytes(),mode if native else None,
                        capped=capped)
        path.unlink()
        if baseline is None:
            baseline = actual
        require(actual==baseline,'different CPU projections or Q8_K activations with automatic selection')
        tests += 1
    print('PASS  auto265','native AVX2' if native else 'non-x86 fallback only',
          'queue',settings['DS4_LANE_XQ'],tests,'settings',len(baseline[1]),'bytes per path',
          'capped',sum(v[3] for v in checks),file=sys.stderr)
