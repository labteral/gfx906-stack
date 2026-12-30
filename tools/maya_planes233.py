#!/usr/bin/env python3
"""Exercise the isolated XS host overlay, or export a local static selection mask."""
import argparse
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, LAYERS, read_trace, require
from maya_copies231 import FOLDS, PROJECTION, SLOTS, choose, load, payload, size, train
from maya_prepare import BUILD_LAYOUTS, COPY_BASES

LAYOUTS = {'planes233': (b'XS233v1\n',70,SLOTS), 'tile238': (b'XS238v1\n',70,SLOTS),
           'pack239': (b'XS239v1\n',62,SLOTS.with_name('maya-pack237-slots.csv')),
           'line247': (b'XS247v1\n',64,SLOTS.with_name('maya-line246-slots.csv')),
           'trit282': (b'XS282v1\n',58,SLOTS.with_name('maya-trit281-slots.csv'))}
COUNT = LAYERS*384
COPY_DEFS = {'pack239':'MAYA_PACK237','line247':'MAYA_LINE246','trit282':'MAYA_TRIT281'}


def encoded(selected,kind='planes233'):
    magic,block_bytes,_ = LAYOUTS[COPY_BASES.get(kind,kind)]
    mask = bytearray(COUNT)
    full = mixed = 0
    for layer,e in selected:
        require(0<=layer<LAYERS and 0<=e<384 and not mask[layer*384+e],'invalid or repeated expert')
        mask[layer*384+e] = 1
        if size(layer)==IQ1:
            full += 1
        else:
            mixed += 1
    require(0<payload(full,mixed,block_bytes)<=4_000_000_000,'empty or oversized mask')
    return magic+mask,(full,mixed)


def save(path,data):
    # The mask is private. Never follow or overwrite an existing destination.
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as out:
        out.write(data)
    require(path.read_bytes()==data,'profile write failed')


def export(trace,gb,dest,kind='planes233'):
    _,block_bytes,slots = LAYOUTS[COPY_BASES.get(kind,kind)]
    headers,windows,_ = read_trace(trace.read_bytes())
    fold,start,_ = FOLDS[-1]
    require(fold=='held' and gb in (1,4),'unsupported prefix or budget')
    scores = train(headers,windows,start)['cpu']
    selected,counts = choose(scores,gb*10**9//(block_bytes*PROJECTION))
    data,check = encoded(selected,kind)
    expected, = [v for v in load(slots,('fold','gb','policy','full','mixed'))
                 if (v['fold'],v['gb'],v['policy'])==(fold,gb,'cpu')]
    require(check==counts==(expected['full'],expected['mixed']),'placement counts differ')
    save(dest,data)
    print(f'Private CPU mask written for {kind}, full={check[0]} mixed={check[1]} payload={payload(*check,block_bytes)}')


def pair_source(source,cpu,h,text,root,*,shared=False):
    from maya_cpu_offline import slice_code
    ready='        if (cache123 && !rank131.empty() && !store && copy_mode'
    begin=source.index('\n        lane_setup();')
    require(begin < source.index('        one_gpu_plan();',begin) < source.index(ready)
            < source.index('        reset();',begin) and source.count(', paired,\n' if shared else ', paired);')==2,
            'wrong paired scales hook')
    (root/'setup.inc').write_text(slice_code(source,'    std::atomic<bool> pair248_ready','\n#endif')+
                                  '\n    void setup() {\n'+slice_code(source,ready,'\n#endif')+'\n    }\n')
    (root/'pick.inc').write_text(slice_code(source,'        const bool paired = !l.mtp','\n#endif')+'\n')
    decl='struct alignas(32) Input253' if shared else 'bool ready248();'
    header=slice_code(h,'struct IqCpu {','/// The layer')+slice_code(h,decl,'\n#endif')
    (root/'decl.inc').write_text(header+'\n')
    body=slice_code(cpu,'#if DS4_TEST_PAIR248 == 1\nnamespace original','void iq_cpu_row_hint(')
    require(body.count('pair248::dispatch(')==3 and body.count('own_rows(')==3,'wrong paired scales dispatch')
    (root/'cpu.inc').write_text(body)
    (root/'extra.inc').write_text(slice_code(text,'inline auto _mm256_load_si256(','\n#endif')+'\n')


def startup_source(source,cpu,root):
    from maya_cpu_offline import slice_code
    require(source.index('\n        one_gpu_path();') < source.index('\n        lane_setup();') <
            source.index('\n        one_gpu_plan();') and
            'void one_gpu_plan() {\n        if (!one_auto) return;' in source, 'HIP startup order')
    (root/'path.inc').write_text(
        slice_code(source,'    static int env_tri(', '\n    }\n')+'\n    }\n'+
        slice_code(source,'    void one_gpu_path() {','\n    }\n')+'\n    }\n')
    (root/'own.inc').write_text(
        slice_code(cpu,'bool iq1_no_pdep() {','\n}\n')+'\n}\n'+
        slice_code(cpu,'std::atomic<bool> g_iq1_on{true};','\n}  // namespace')+'\n'+
        slice_code(cpu,'void iq_cpu_iq1s_rows(bool on) {','\n')+'\n')


def check_pair(exe,root,env,native,kind):
    switch='DS4_TEST_'+kind.upper()
    others=['DS4_TEST_'+name.upper() for name in ('pair248','stage251','index259') if name!=kind]
    for mode in (1,3):
        opts={**env,switch:'1',**dict.fromkeys(others,'0')}
        run=sp.run([exe,str(mode)],cwd=root,env=opts,text=True,capture_output=True,timeout=180)
        if native and run.returncode==77:
            print('SKIP  native host lacks AVX2, F16C or FMA')
            return
        require(run.returncode==0,'paired scales fixture failed\n'+run.stderr[-550:])
        require(run.stderr.splitlines()==[f'ds4: {kind} ready',f'ds4: {kind} selected n=5120 fma={mode}',
                                          f'ds4: {kind} selected n=2304 fma={mode}'],'wrong paired scales markers')
        print('PASS ',exe.name,kind,'fma='+str(mode),run.stdout.strip())
    for flag in ('0','10',''):
        disabled=sp.run([exe],cwd=root,env={**env,switch:flag,**dict.fromkeys(others,'1')},
                        text=True,capture_output=True,timeout=180)
        require(disabled.returncode==0 and not disabled.stdout and not disabled.stderr,
                'unexpected paired scales control dispatch')


def copy_source(source,cpu,h,root,paired):
    from maya_cpu_offline import slice_code
    from maya_iq1_single import TOOLS
    model = slice_code(source,'    // Immutable after publication.','    int recent_n = 0;')
    require(model.endswith('#endif\n'),'unclosed model snippet')
    (root/'setup.inc').write_text(model.removesuffix('#endif\n'))
    (root/'pick.inc').write_text(slice_code(source,'        const Bank233* bank233 =','\n        };')+
                                 '\n        };\n')
    require(source.count('pick233(en,X)')==2 and source.count('setup233();')==1 and
            source.index('\n        lane_setup();')<source.index('        setup233();')<source.index(
                '        reset();',source.index('\n        lane_setup();')), 'wrong placement hook')
    header = slice_code(h,'struct IqCpu {','/// The layer') + slice_code(h,'struct Packed233;','\n#endif')
    (root/'decl.inc').write_text(header+'\n')
    body = slice_code(cpu,'#if DS4_TEST_PLANES233 == 1\n// Static host copies','void iq_cpu_row_hint(')
    require(body.count('rows233(*copy233,')==(2 if paired else 3) and body.count('own_rows(')==3,
            'wrong dispatch hooks')
    (root/'cpu.inc').write_text(body)
    adapter = (TOOLS/'maya_planes232_test.hpp').read_text()
    extra, marker, other = adapter.partition('// Select the reader after the shared emulation helpers.')
    require(marker, 'missing common emulation helpers')
    if paired:
        extra += slice_code(other, '#ifdef MAYA_EMULATE', '#include "maya_tile236.hpp"')
        require('buf.data(),2*r0,2*r1' in body,'missing paired row dispatch')
    (root/'extra.inc').write_text(extra)


def fixture(maya,sanitize,cross,kind='planes233'):
    from maya_cpu_offline import public_tree
    from maya_hip_build import build_env
    from maya_prepare import TRIALS, inventory, overlay, patch
    from maya_iq1_single import TOOLS, prepare
    with tempfile.TemporaryDirectory(prefix='maya-planes-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        def run(cmd):
            return sp.run(cmd,cwd=root,env=env,stdout=sp.PIPE,check=True,timeout=180)
        prepare(maya.resolve(),root,run)
        path, folder = public_tree(root,maya.resolve(),env,False)
        patch(root,'maya-rounds142.patch')
        original = inventory(root/'maya')
        trial = TRIALS[kind]
        layout = COPY_BASES.get(kind,kind)
        original_weights = kind in ('pair248','stage251','index259')
        block_bytes = 50 if original_weights else LAYOUTS[layout][1]
        paired = kind!='planes233'
        overlay(root,trial)
        source = path.read_text()
        cpu = (folder/'ds4_iq_cpu.cpp').read_text()
        startup_source(source,cpu,root)
        h = (folder/'ds4_gguf_cpu.hpp').read_text()
        for include in trial.headers():
            shutil.copyfile(folder/include,root/include)
        text = (root/'maya_iq1_single.cpp').read_text()
        if original_weights:
            pair_source(source,cpu,h,text,root)
        else:
            copy_source(source,cpu,h,root,paired)
        (root/'support.inc').write_text(text[:text.index('void check(const Case& c) {')]+'}\n')
        overlay(root,trial,reverse=True)
        require(inventory(root/'maya')==original,'incomplete reversal')
        flags = ['-std=c++20','-fno-fast-math','-ffp-contract=off',*trial.flags('trial','CXX'),
                 '-pthread','-I',root,f'-DFIXTURE_TAG={layout[-3:]}',f'-DFIXTURE_BYTES={block_bytes}']
        if layout in COPY_DEFS:
            flags.append(f'-D{COPY_DEFS[layout]}=DS4_TEST_PLANES233')
        if kind=='cap304':
            flags.append('-DDS4_TEST_CAP304=1')
        if sanitize:
            flags += ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
        else:
            flags += ['-O3']
        src = TOOLS/'maya_planes233.cpp'
        for cc in cross:
            run([*shlex.split(cc),*flags,'-c',src,'-o','target.o'])
            print('PASS  x86-64 compile only',cc)
        cc = shlex.split(os.environ.get('CXX','c++'))
        for native in (False,True):
            if native and platform.machine().lower() not in ('x86_64','amd64'):
                continue
            exe = root/('native' if native else 'emulated')
            run([*cc,*flags,*([] if native else ['-DMAYA_EMULATE']),src,'-o',exe])
            env = {**env, **trial.settings('trial')}
            env.pop('DS4_IQ1_PDEP',None)
            for value in (None,'0'):
                off = env.copy()
                if value is None:
                    off.pop('DS4_IQ1S_ROWS')
                else:
                    off['DS4_IQ1S_ROWS'] = value
                result = sp.run([exe,'rows-off'],cwd=root,env=off,text=True,capture_output=True,timeout=30)
                if native and result.returncode==77:
                    break
                require(result.returncode==0 and not result.stdout and not result.stderr,
                        'HIP row gate did not reject disabled setup\n'+result.stderr[-500:])
            if result.returncode==77:
                print('SKIP  native host lacks AVX2, F16C or FMA')
                continue
            print('PASS ',exe.name,kind,'HIP row gate, unset and zero both bypass IQ1_S')
            if original_weights:
                check_pair(exe,root,env,native,kind)
                continue
            common = dict(env,DS4_TEST_PLANES233='1',DS4_TEST_PLANES233_FILE='selection')
            for value in (('0','1','10') if kind in BUILD_LAYOUTS else ('0',)):
                (root/'selection').unlink(missing_ok=True)
                check = sp.run([exe],cwd=root,env=dict(common,DS4_TEST_BUILD242=value),
                               text=True,capture_output=True,timeout=180)
                if native and check.returncode==77:
                    print('SKIP  native host lacks AVX2, F16C or FMA')
                    break
                require(check.returncode==0, 'host fixture failed\n'+check.stderr[-550:])
                lines = check.stderr.splitlines()
                if kind=='cap304':
                    require(lines[1:2]==['ds4: cap304 selected original rows'],'missing copy bypass')
                    lines.pop(1)
                if kind in BUILD_LAYOUTS:
                    require(lines and re.fullmatch(rf"ds4: build242 table={int(value=='1')} us=[1-9]\d*",lines.pop(0)),
                            'wrong copy encoder or no timing')
                require(lines==[f'ds4: {layout} ready full=1 mixed=1 skipped=1 bytes={payload(1,1,block_bytes)}',
                                f'ds4: {layout} selected gate_up',f'ds4: {layout} selected down'],
                        'unexpected readiness or dispatch markers')
            if check.returncode==77:
                continue
            for value in ('0','10','1'):
                failed = value=='1'
                disabled = sp.run([exe,'control',*(['oom'] if failed else [])],cwd=root,
                                  env=dict(env,DS4_TEST_PLANES233=value,DS4_TEST_PLANES233_FILE='selection'),
                                  text=True,capture_output=True,timeout=180)
                expected = f'ds4: {layout} unavailable, using original rows\n' if failed else ''
                require(disabled.returncode==0 and disabled.stderr==expected and not disabled.stdout,
                        'unexpected control dispatch or failed setup')
            print('PASS ',exe.name,kind,check.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--maya',type=Path)
    mode.add_argument('--trace',type=Path)
    parser.add_argument('--trial',choices=(*LAYOUTS,*COPY_BASES,'pair248','stage251','index259'),default='planes233')
    parser.add_argument('--gb',type=int,choices=(1,4))
    parser.add_argument('--private-out',type=Path)
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--cross',action='append',default=[],metavar='CXX')
    opt = parser.parse_args()
    if opt.trace:
        if opt.trial in ('pair248','stage251','index259'):
            parser.error('this trial uses the original weights and needs no mask')
        if not opt.gb or not opt.private_out or opt.sanitize or opt.cross:
            parser.error('--trace requires --gb and --private-out only')
        try:
            export(opt.trace,opt.gb,opt.private_out,opt.trial)
        except (ValueError,OSError) as exc:
            sys.exit('FAIL  cannot create private mask, check capture and unused output path ('+
                     type(exc).__name__+')')
    else:
        if opt.gb or opt.private_out or (opt.cross and opt.sanitize):
            parser.error('use --maya with optional --sanitize or --cross')
        fixture(opt.maya,opt.sanitize,opt.cross,opt.trial)


if __name__ == '__main__':
    main()
