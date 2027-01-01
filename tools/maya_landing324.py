#!/usr/bin/env python3
"""Replay rank131 landing publication with failed reads and copies, without a GPU."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import TOOLS, public_tree, require, slice_code
from maya_hip_build import build_env

PATCH = TOOLS/'maya-landing324.patch'


def extract(src, trial):
    # Keep the actual unmap, eligibility, readback, publication and flush order.
    dest = 'bool' if trial else 'void'
    head = slice_code(src, f'    {dest} rc_tick(', '        const double t_tick')
    loop = slice_code(src, '            auto set_tab = [&](int e, int i)',
                      '            for (int i = 0; i < l.rc_n; ++i) {   // the fills done:')
    tick = slice_code(src, f'    {dest} cache_tick(', '    // (DS4_COPY_SWAP) the moves')
    if trial:
        require(src.count('!rc_drain(')==3 and src.count('!cache_tick(')==3 and
                src.count('ok = cache_tick(T);')==1, 'unchecked verification result')
        require(src.index('ok = cache_tick(T);') < src.index('sqs[(size_t) sv[i]].pos += lens[i];'),
                'advanced a sequence before verification')
        require('const bool ok = rc_tick(false);\n        tick_flush();\n        return ok;' in src,
                'missing drain flush')
    body = '        auto& upd = tick_upd; auto& l = layer; const int nm = l.nm;\n'
    if trial:
        body += slice_code(src[src.index(head):], '        bool verified = true;', '        if (rc_cs.empty())')
        loop += slice_code(src, '        rc_prefill_warm = false;\n        return verified;', '\n    }')
    return head + body + loop + '\n    }\n' + tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='maya-landing-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        env['GIT_CEILING_DIRECTORIES'] = str(root)
        path, _ = public_tree(root, opt.maya, env, False)
        base = path.read_bytes()
        cmd = ['git','apply','--no-index','--whitespace=error']
        sp.run([*cmd, PATCH], cwd=root/'maya', env=env, check=True)
        changed = path.read_bytes()
        sp.run([*cmd, '-R', PATCH], cwd=root/'maya', env=env, check=True)
        require(path.read_bytes()==base, 'landing patch reversal')
        for label, src in [('base',base), ('trial',changed)]:
            (root/(label+'.inc')).write_text(extract(src.decode(),label=='trial'))
        flags = ['-std=c++20','-Wall','-Wextra','-Werror','-Wno-unused-parameter','-O2']
        if opt.sanitize:
            flags += ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
        exe = root/'landing'
        sp.run([os.environ.get('CXX','c++'),*flags,'-I',root,TOOLS/'maya_landing324.cpp','-o',exe],
               cwd=root,env=env,check=True)
        check = sp.run([exe],cwd=root,env=env,capture_output=True,text=True,timeout=30)
        require(check.returncode==0,check.stderr[-600:])
        print(check.stdout.strip())
        print('PASS  rank131 source and patch reversal')


if __name__ == '__main__':
    main()
