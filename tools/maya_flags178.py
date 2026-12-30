#!/usr/bin/env python3
"""Exercise delayed device-flag publication before the 32-bit sequence wraps."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_ack177 import SHA, TOOLS, build_env, kernel, public_tree, require, slice_code
from maya_prepare import TRIALS

PATCH = TOOLS/'maya-flags178.patch'


def extract(tmp, path, headers, env, mode=None):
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
    body = kernel(after)
    if mode:
        extra = TOOLS / TRIALS[mode].patch
        sp.run([*cmd, extra], cwd=tmp/'maya', env=env, check=True)
        active = pcie.read_text()
        sp.run([*cmd, '-R', extra], cwd=tmp/'maya', env=env, check=True)
        require(pcie.read_text() == after and 'D.blocks = std::max(1, std::min(128, sms));' in model,
                'peer overlay rollback or geometry')
        body = kernel(active)
        after = active
    if mode == 'nap227':
        site = '__builtin_amdgcn_s_sleep(1);'
        require(active.count(site) == body.count(site) == 2, 'expected sequence and matrix pauses')
        body = body.replace(site, 'PEER_PAUSE(0, df[0] != seq);', 1).replace(
            site, 'PEER_PAUSE(1+r, df[0] == seq && df[f] != seq && df[kPullCnt+f] != seq);')
    require(path.read_text() == model, 'host source changed')
    sp.run([*cmd, '-R', PATCH], cwd=tmp/'maya', env=env, check=True)
    require(before == pcie.read_text(), 'patch reversal')
    (tmp/'layout.inc').write_text(slice_code(after, 'constexpr int kPullEnt', "// the device's clock in ns"))
    (tmp/'kernel.inc').write_text(body)
    (tmp/'base.inc').write_text(kernel(before))


def poll_events(body):
    events = []
    for line in body.splitlines():
        op = line.split()
        if not op:
            continue
        if op[0] == 's_sleep':
            require(op[1:] == ['1'], 'wrong pause duration')
            events.append('pause')
        elif op[0] in ('flat_load_dword', 'global_load_dword') and 'glc' in op:
            offset = re.search(r'\boffset:(\d+)', line)
            events.append((op[0].split('_')[0], int(offset[1]) if offset else 0))
    return events


def check_pauses(body):
    """Check the order of the four retry sites in the pinned gfx906 assembly."""
    # First test of df[0], retry, then the separate host sequence poll.
    expected = [('flat', 0), 'pause', ('flat', 0), ('flat', 0)]
    for r in range(3):
        success = ('global', 4*(1+r))
        failure = ('global', 4*(50+r))
        expected += [success, failure, 'pause', success, ('flat', 144+4*r), ('flat', 400)]
    require(poll_events(body) == expected, 'review peer retries and host polls')


def check_banks(body):
    """One 32-bit device flag load per matrix loop and the original host reads."""
    expected = [('flat', 0), ('flat', 0)]
    for r in range(3):
        expected += [('global', 4*(1+r)), ('flat', 144+4*r), ('flat', 400)]
    require(poll_events(body) == expected and body.count('buffer_wbinvl1_vol') == 11,
            'review banked flag loads or cache invalidations')


def audit(root, maya, inputs, clang, mode):
    from maya_fetch_hip import fetch_compiler
    from maya_prepare import patch
    build = fetch_compiler(root, maya, inputs, clang)
    trial = TRIALS[mode]
    baseline = trial.flags('control', 'HIP')
    def control(body):
        require('s_sleep' not in body and body.count('buffer_wbinvl1_vol') == 14, 'review control')
    check = {'nap227': check_pauses, 'bank228': check_banks}[mode]
    patch(root, PATCH.name)
    ref = build('flags178', *baseline, check=control)
    patch(root, trial.patch)
    require(ref == build('disabled', *baseline, check=control), 'disabled overlay changed control')
    require(ref != build(mode, *trial.flags('trial', 'HIP'), check=check), 'no device change')
    patch(root, trial.patch, reverse=True)
    require(ref == build('restored', *baseline, check=control), 'device rollback mismatch')
    print('PASS ', mode, 'peer polls, control and rollback byte-identical', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    for name in ('nap227', 'bank228'):
        modes.add_argument('--'+name, dest='mode', action='store_const', const=name)
    parser.add_argument('--inputs', type=Path, help='audit peer polls in the pinned HIP build')
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    if opt.inputs and not opt.mode:
        parser.error('--inputs requires --nap227 or --bank228')
    bank = opt.mode == 'bank228'
    reports = []
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp,opt.maya.resolve(),env,False)
        extract(tmp,path,headers,env,opt.mode)
        flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if opt.sanitize else ['-O2']
        for enabled in (0,1):
            exe = tmp/f'flags{enabled}'
            sp.run([opt.cxx,'-std=c++20','-Wall','-Wextra','-Werror',*flags,'-I',tmp,
                    f'-DDS4_TEST_FLAGS178={1 if opt.mode else enabled}',
                    f'-DDS4_TEST_NAP227={enabled if opt.mode == "nap227" else 0}',
                    f'-DDS4_TEST_BANK228={enabled if bank else 0}',f'-DMAYA_CHECK_BANKS={int(bank)}',
                    TOOLS/'maya_flags178.cpp','-o',exe],
                   cwd=tmp,env=env,check=True)
            result = sp.run([exe],cwd=tmp,env=env,check=True,timeout=90,text=True,
                            stdout=sp.PIPE if bank else None)
            if bank:
                reports.append(list(csv.reader(result.stdout.splitlines())))
    if opt.inputs:
        with tempfile.TemporaryDirectory(prefix='maya-peer-') as name:
            audit(Path(name).resolve(), opt.maya.resolve(), opt.inputs.resolve(), opt.clang, opt.mode)
    if bank:
        writer = csv.writer(sys.stdout,lineterminator='\n')
        writer.writerow(['case','schedules','flags178_reads','bank228_reads'])
        for expected, a, b in zip(('ready','failed','delayed','mixed'), *reports, strict=True):
            require(a[:2] == b[:2] and a[0] == expected and 0 < int(b[2]) <= int(a[2]), 'poll comparison')
            writer.writerow([*a,b[2]])


if __name__ == '__main__':
    main()
