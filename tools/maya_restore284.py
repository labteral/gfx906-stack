#!/usr/bin/env python3
"""Check the transfer inverse on CPU or cross-link Linux fixtures without touching a GPU."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode=True
from maya_ack177 import fetch_records
from maya_build242 import prepare, encoder, require, TOOLS
from maya_hip_build import build_env, headers, hip_flags, public_tree
from maya_linux import TARGET, START, END, bundles, libraries
from maya_policy_replay import write

DATA=TOOLS.parent/'docs/data/maya-restore284.csv'
HOST=TOOLS/'maya_restore284.cpp'
DEVICE=TOOLS/'maya_restore284.hip'
FIELDS=('mode','kernel','linux_bytes','linux_sha256','text_bytes','text_sha256','vgpr','sgpr','lds',
        'barriers','global_lookup_sites','lds_lookup_sites','shuffle_sites','wait_sites')
LIBS={'libamdhip64.so.7','libstdc++.so.6','libgcc_s.so.1','libc.so.6'}


def audit(rows):
    require(len(rows)==6 and all(tuple(r)==FIELDS for r in rows),'expected six kernels')
    controls=set()
    variants=set()
    executables=set()
    for i,r in enumerate(rows):
        mode,trial=divmod(i,2)
        require(int(r['mode'])==mode and r['kernel']==('restore' if trial else 'original'),'wrong kernel order')
        require(all(re.fullmatch('[a-f0-9]{64}',r[k]) for k in ('linux_sha256','text_sha256')),'bad digest')
        require(all(0<int(r[k]) for k in ('linux_bytes','text_bytes','vgpr','sgpr','wait_sites')),'bad resources')
        resources=tuple(int(r[k]) for k in ('lds','barriers','global_lookup_sites','lds_lookup_sites','shuffle_sites'))
        if trial:
            variants.add(r['text_sha256'])
            require(resources==((1728,2240,16192)[mode],2,4-mode*2,mode*2,2),'changed inverse loop')
            for k in ('linux_bytes','linux_sha256'):
                require(rows[i-1][k]==r[k],'kernels from different executables')
        else:
            controls.add(tuple(r[k] for k in FIELDS[4:]))
            require(resources==(0,0,0,0,0),'unexpected control work')
            executables.add(r['linux_sha256'])
    require(len(controls)==1 and len(variants)==len(executables)==3,'constant control and distinct trials required')


def inspect(root,env,cc,exe,mode):
    def tool(name,*args):
        return sp.check_output([cc.with_name(name),*args],cwd=root,env=env,text=True,timeout=60)
    data=exe.read_bytes()
    info=tool('llvm-readelf','-h','-lW','-d','-S',exe)
    require(all(x in info for x in ('X86-64','NOW PIE','GNU_RELRO','/lib64/ld-linux-x86-64.so.2')) and
            'RPATH' not in info and 'RUNPATH' not in info and
            set(re.findall(r'\(NEEDED\).*?\[([^]]+)\]',info))==LIBS,'unexpected Linux build')
    require(os.fsencode(root) not in data and os.fsencode(TOOLS) not in data,'embedded local path')
    off,n=(int(x,16) for x in re.search(r'\] \.hip_fatbin\s+PROGBITS\s+\w+ (\w+) (\w+)',info).groups())
    image,=bundles(data[off:off+n])
    co=root/f'linked-{mode}.co'
    co.write_bytes(image)
    head=tool('llvm-readobj','--file-header',co)
    require(all(k in head for k in ('AMDGPU_HSA','AMDGCN_GFX906','SRAMECC_ON','XNACK_OFF'))
            and not tool('llvm-nm','-u',co).strip(),'wrong device image')
    notes=tool('llvm-readobj','--notes',co)
    for key,value in (('wavefront_size','64'),('max_flat_workgroup_size','256')):
        require(re.findall(rf'^    \.{key}:\s+(\d+)',notes,re.M)==[value]*2,'wrong launch geometry')
    records=fetch_records(tool,co)
    require(set(records)=={'restore284_copy','restore284_original'},'wrong linked kernels')
    asm=tool('llvm-objdump','-d','--mcpu=gfx906',co)
    for kind,name in (('original','restore284_original'),('restore','restore284_copy')):
        r=records[name]
        require(not any(r[k] for k in ('private_segment_fixed_size','sgpr_spill_count','vgpr_spill_count')),
                'unexpected scratch or spill')
        body=asm.split(f'<{name}>:',1)[1].split('s_endpgm',1)[0]
        ops=re.findall(r'^\s+([a-z0-9_]+)\s+',body,re.M)
        read='global_load_dword'+('x4' if kind=='original' else '')
        store=read.replace('load','store')
        require(ops.count(read)==ops.count(store)==1 and ops.index(read)<ops.index(store),'unexpected transfer')
        # Count sites in the copy body alone. LDS initialization is paid once per work group.
        loop=ops[ops.index(read):ops.index(store)+1]
        yield dict(mode=mode,kernel=kind,linux_bytes=len(data),linux_sha256=hashlib.sha256(data).hexdigest(),
                   text_bytes=r['text_bytes'],text_sha256=r['sha256'],vgpr=r['vgpr_count'],sgpr=r['sgpr_count'],
                   lds=r['group_segment_fixed_size'],barriers=loop.count('s_barrier'),
                   global_lookup_sites=loop.count('global_load_ushort'),lds_lookup_sites=loop.count('ds_read_u16'),
                   shuffle_sites=loop.count('ds_bpermute_b32'),wait_sites=loop.count('s_waitcnt'))


def cross(root,env,opt):
    cc=Path(shutil.which(opt.clang) or opt.clang).resolve()
    print(sp.check_output([cc,'--version'],text=True,env=env).splitlines()[0],file=sys.stderr)
    sysroot=headers(root,opt.inputs,env)
    libraries(root,opt.link_inputs or opt.inputs,env)
    public_tree(root,opt.maya.resolve(),env,True)
    hip,_=hip_flags(cc,sysroot,TARGET)
    def run(cmd):
        sp.run(cmd,env=env,cwd=root/'maya',check=True,timeout=180)
    host=[cc,'--target=x86_64-linux-gnu','--sysroot='+str(sysroot),'-std=c++20','-O3','-nostdinc++']
    for sub in ('c++/12','x86_64-linux-gnu/c++/12','x86_64-linux-gnu/c++/12/backward','x86_64-linux-gnu',''):
        host+=['-isystem',str(sysroot/'usr/include'/sub)]
    flags=['-fPIC','-DRESTORE284_RUNNER=1','-I',root,'-ffile-prefix-map='+str(TOOLS)+'=.',
           '-ffile-prefix-map='+str(root)+'=.','-Werror=format']
    lib=root/'libs'
    run([*host,*flags,'-c',HOST,'-o',root/'host.o'])
    rows=[]
    files=[]
    for mode in range(3):
        exe=root/f'restore284-{mode}'
        run([*hip,*flags,f'-DRESTORE284_LDS={mode}','--no-offload-new-driver','-Xoffload-linker','--threads=1',
             '-cuid=maya_restore284','-c',DEVICE,'-o',root/'gpu.o'])
        run(['ld.lld','-m','elf_x86_64','-pie','--no-undefined','--threads=1','--as-needed','--gc-sections',
             '-z','relro','-z','now','-z','noexecstack','--dynamic-linker=/lib64/ld-linux-x86-64.so.2',
             '--build-id','-o',exe,*(lib/x for x in START),root/'host.o',root/'gpu.o',*(lib/x for x in END)])
        rows.extend(inspect(root,env,cc,exe,mode))
        files.append(exe)
    audit(rows)
    if opt.out:
        opt.out.mkdir(mode=0o700)
        for src in files:
            with (opt.out/src.name).open('xb') as dest:
                dest.write(src.read_bytes())
                os.fchmod(dest.fileno(),0o700)
    write(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--maya',type=Path,help='pinned Maya checkout for CPU parity')
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--inputs',type=Path,help='pinned ROCm headers and Linux packages')
    parser.add_argument('--link-inputs',type=Path,help='separate directory for the six link inputs')
    parser.add_argument('--clang',default='clang++')
    parser.add_argument('--out',type=Path,help='optional fresh directory outside the checkout for the three Linux probes')
    opt=parser.parse_args()
    if (opt.inputs or opt.sanitize) and not opt.maya:
        parser.error('building requires --maya')
    if (opt.link_inputs or opt.out) and not opt.inputs:
        parser.error('--link-inputs and --out require --inputs')
    if opt.out and (opt.out.exists() or opt.out.is_symlink() or
                    any(opt.out.resolve().is_relative_to(p.resolve()) for p in (TOOLS.parent,opt.maya))):
        parser.error('choose a new path outside both checkouts')
    if not opt.maya:
        with DATA.open(newline='') as f:
            audit(list(csv.DictReader(f)))
        print('PASS  restore284 Linux links and table load sites')
        return
    with tempfile.TemporaryDirectory(prefix='maya-restore284-') as name:
        tmp=Path(name).resolve()
        env=build_env(tmp)
        def run(cmd):
            return sp.run(cmd,cwd=tmp,env=env,capture_output=True,check=True,timeout=180)
        prepare(opt.maya.resolve(),tmp,run)
        encoder(tmp,(58,))
        flags=['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all'] if opt.sanitize else ['-O3']
        exe=tmp/'cpu'
        sp.run([*shlex.split(os.environ.get('CXX','c++')),'-std=c++20','-I',tmp,'-Wall','-Wextra','-Werror',
                *flags,HOST,'-o',exe],cwd=tmp,env=env,check=True,timeout=180)
        sp.run([exe],cwd=tmp,env=env,check=True,timeout=180)
        if opt.inputs:
            cross(tmp,env,opt)


if __name__=='__main__':
    main()
