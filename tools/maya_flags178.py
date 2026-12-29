#!/usr/bin/env python3
"""Exercise delayed device-flag publication before the 32-bit sequence wraps."""
import argparse
import hashlib
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ack177 import SHA, TOOLS, build_env, kernel, public_tree, require, slice_code

PATCH = TOOLS/'maya-flags178.patch'


def extract(tmp, path, headers, env):
    pcie = headers/'ds4_pcie.cuh'
    require(hashlib.sha256(pcie.read_bytes()).hexdigest() == SHA, 'unexpected PCIe header')
    before = pcie.read_text()
    model = path.read_text()
    for channel in ('D.dflag', 'D.cflag'):
        require(model.count(f'dalloc(d, {channel}, pcie::kPullFlags, err)') == 1, 'allocation extent')
    require('DeviceInit init = DeviceInit::zero' in model and 'cudaMemsetAsync(v, 0, b, d.st)' in model,
            'check initial flag values')
    cmd = ['git','apply','--no-index','--whitespace=error']
    sp.run([*cmd, PATCH], cwd=tmp/'maya', env=env, check=True)
    after = pcie.read_text()
    require(path.read_text() == model, 'host source changed')
    sp.run([*cmd, '-R', PATCH], cwd=tmp/'maya', env=env, check=True)
    require(before == pcie.read_text(), 'patch reversal')
    (tmp/'layout.inc').write_text(slice_code(after, 'constexpr int kPullEnt', "// the device's clock in ns"))
    (tmp/'kernel.inc').write_text(kernel(after))
    (tmp/'base.inc').write_text(kernel(before))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp,opt.maya.resolve(),env,False)
        extract(tmp,path,headers,env)
        flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        for active in (0,1):
            exe = tmp/f'flags{active}'
            sp.run([opt.cxx,'-std=c++20','-Wall','-Wextra','-Werror',*flags,'-I',tmp,
                    f'-DDS4_TEST_FLAGS178={active}',TOOLS/'maya_flags178.cpp','-o',exe],
                   cwd=tmp,env=env,check=True)
            sp.run([exe],cwd=tmp,env=env,check=True,timeout=90)


if __name__ == '__main__':
    main()
