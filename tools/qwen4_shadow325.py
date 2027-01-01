#!/usr/bin/env python3
"""Verify Qwen4 expert shadow publication and rollback on pinned Strata sources."""
from pathlib import Path
import shutil
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_diag as diag
import qwen4_windows322_check as writer
from qwen4_offline import between, require, run

PATCH = Path(__file__).with_suffix('.patch')
CACHE = Path('engine/src/core/expert_cache.cpp')
HEADER = Path('engine/include/strata/core/expert_cache.hpp')
PATHS = (HEADER, CACHE, writer.SOURCE)
EXTRA = {**writer.EXTRA, CACHE:'4dfaff951cb38f61385ec1758be2c407ab4f5ec5',
         HEADER:'42303e67d872047d569ac4501c57057571ff958a'}


def scope(work, data):
    stat = run(work,['git','apply','--no-index','--numstat','-'],data=data,stage='shadow patch scope')
    expected = [f'{p}\t{m}\t{path}' for (p,m),path in zip(((1,1),(31,14),(1,1)),PATHS)]
    require(stat.decode().splitlines()==expected, 'unexpected shadow patch scope')
    print('PASS  shadow capture, declaration and refill caller')


def exercise(work, env, data, cc, flags):
    def snapshot():
        return {p:(work/p).read_bytes() for p in PATHS}
    def apply(delta, *args):
        run(work,['git','apply','--no-index','--whitespace=error',*args,'-'],data=delta,stage='shadow patch')
    before = snapshot()
    apply(data)
    after = snapshot()
    require(after[writer.SOURCE].count(b'if (!p.cache->shadow_capture(p.lent, p.first_now, e)) return false;')==1,
            'lost capture error')
    if cc:
        apply(diag.PATCH.read_bytes())
        # Also fixes the literal percent in generate.cpp's help for -Werror.
        apply(writer.PATCH.read_bytes())
        for src,marker in ((CACHE,b'ExpertCache::shadow_capture:'),(writer.SOURCE,b'refilling a lent slot failed')):
            dest = work/(src.stem+'.o')
            sp.run([cc,*flags,'-DSTRATA_HAVE_DFLASH2=1','-DSTRATA_VERSION="0.1.80"',
                    '-Wno-unused-value','-Wno-deprecated-declarations','-Werror','-c',src,'-o',dest],
                   cwd=work,env=env,check=True)
            obj = dest.read_bytes()
            require(obj[:6]==b'\x7fELF\x02\x01' and obj[16:20]==b'\x01\x00\x3e\x00'
                    and marker in obj and b'shadow_capture' in obj,'wrong HIP object')
        apply(writer.PATCH.read_bytes(),'-R')
        apply(diag.PATCH.read_bytes(),'-R')
        require(snapshot()==after,'compiler fixes changed the shadow patch')
        print('PASS  full Linux x86-64 expert_cache.o and generate.o with HIP')
    apply(data,'-R')
    require(snapshot()==before,'shadow patch reversal')
    print('PASS  pinned Strata through 0067, byte-exact rollback')
    for arm,src in (('base',before),('trial',after)):
        text = between(src[CACHE].decode(),'void ExpertCache::shadow_drop()', 'bool ExpertCache::sync_queued(')
        (work/(arm+'.inc')).write_text(text.replace('void ExpertCache::','void ').replace('bool ExpertCache::','bool '))
    compiler = shutil.which('c++',path=env['PATH'])
    require(compiler,'native C++ compiler required')
    fixture = PATCH.with_suffix('.cpp').resolve()
    for gfx in (0,1):
        exe = work/'shadow'
        opt = ['-DSTRATA_HIP_GFX906=1'] if gfx else []
        sp.run([compiler,'-std=c++17','-Wall','-Wextra','-Werror','-O2','-I.',*opt,fixture,'-o',exe],
               cwd=work,env=env,check=True)
        result = sp.run([exe],cwd=work,env=env,text=True,capture_output=True,timeout=10)
        require(result.returncode==0,'shadow test failed '+result.stderr[-600:])
        print(result.stdout.strip())


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__,PATCH,scope,exercise,extra_blobs=EXTRA)
    except (OSError,ValueError,sp.SubprocessError) as exc:
        sys.exit(f'FAIL  {exc}')
