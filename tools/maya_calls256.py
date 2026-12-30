#!/usr/bin/env python3
"""Check whole CPU expert calls offline. Timing needs explicit opt-in on an idle Linux x86-64 host."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import os
from pathlib import Path
import platform
import re
import shutil
from statistics import median
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_lane254 as lane
import maya_index260 as index
from maya_cpu_offline import require
from maya_iq1_bench import summary

TRIALS = {'stage251': ('stock','stage251'), 'share253': ('stage251','share253'),
          'combined': ('stock','share253'), 'index259': ('stage251','index259'),
          'shared259': ('share253','shared259'), 'reuse259': ('index259','shared259')}
SCHEDULES = {r[0]: r for r in lane.SCHEDULES}
# Most frequent singleton shapes in the two development intervals. Each
# digit counts the CPU experts using one input. "4" already has a name.
COMMON = ('21','1','31','22','321','2','32','211','11','3','42','221','33','2211','3221','4')
# Distinct inputs and output slots.
LAYOUTS = {'shared': (1,4), 'distinct': (4,4), 'mixed': (3,6)}
LAYOUTS.update({'fan-'+s: (len(s),sum(map(int,s))) for s in COMMON if s!='4'})


@dataclass(frozen=True)
class Case:
    layout: str
    workers: int
    banks: int
    td: int
    schedule: str

    @property
    def groups(self):
        return 4 if self.layout=='mixed' else LAYOUTS[self.layout][1]

    @property
    def jobs(self):
        _,flow,tickets,_ = SCHEDULES[self.schedule]
        return self.groups*(36+80+flow) + tickets*LAYOUTS[self.layout][0]

    @property
    def size(self):
        # Entire scratch including unused positions and one sentinel row per buffer.
        slots = LAYOUTS[self.layout][1]
        return 4*((16+slots+1)*5120 + (slots+1)*(2304+5120))


def common_cases(td):
    """Run each shape once with a single weight bank and rotate the four schedules."""
    for i, shape in enumerate(COMMON):
        layout = 'shared' if shape=='4' else 'fan-'+shape
        yield Case(layout,4,1,td,tuple(SCHEDULES)[i%len(SCHEDULES)])


def weights(src):
    """Size the synthetic weight bank to the requested group count only."""
    src = lane.modified(src,'std::vector<uint8_t> matrices[ne][3];',
                        'std::vector<std::array<std::vector<uint8_t>,3>> matrices;')
    return lane.modified(src,'explicit Native(int td) {',
                         'explicit Native(int td,uint32_t seed=0x128191u,int count=ne) '
                         ': state(seed), matrices(size_t(count)) {')


def prepare(root,args,env):
    base = lane.prepare(root,args.maya,args.llama,env)
    for name in ('maya_calls256.hpp','maya_calls256_probe.cpp','maya_banks.hpp'):
        shutil.copyfile(lane.TOOLS/name,root/name)
    w = root/'weights254.inc'
    w.write_text(weights(w.read_text()))
    return base,index.build(root,env,lambda: lane.build(root,env,args.jobs,calls=True))


def inspect(case,arm,passes,energy,lines,raw):
    marker = lane.markers(lines,index.verify(lines,arm),down=case.td==19)
    inputs,slots = LAYOUTS[case.layout]
    calls = passes or case.banks
    pat = (rf'calls256 layout={case.layout} workers={case.workers} banks={case.banks} td={case.td} '
           rf'calls={calls} slots={slots} inputs={inputs} jobs={case.jobs*calls} fma=([13]) ns=(\d+) uj=(\d+)')
    rows = [s for s in lines if s.startswith('calls256')]
    record = re.fullmatch(pat,rows[0]) if len(rows)==1 else None
    require(record,'wrong worker, shape or job coverage')
    fma,ns,uj = map(int,record.groups())
    require(marker in (0,fma),'reader calibration changed')
    require((ns>=10_000_000 if passes else ns==0) and (uj>0 if energy else uj==0),
            'missing counter, unexpected timing or interval under 10 ms')
    require(len(raw)==(case.banks+1)*case.size,'incomplete output')
    unique = {raw[j*case.size:(j+1)*case.size] for j in range(case.banks)}
    require(len(unique)==case.banks and raw[-case.size:]==raw[-2*case.size:-case.size],
            'duplicated bank or changed last call')
    return fma,ns,uj


def package(zone,cpus,root=Path('/sys')):
    """Reject subzones, multi-package CPU masks and unavailable counters."""
    require(0<=zone<256 and cpus,'invalid RAPL zone or empty CPU mask')
    sockets = {int((root/f'devices/system/cpu/cpu{c}/topology/physical_package_id').read_text()) for c in cpus}
    folder = root/f'class/powercap/intel-rapl:{zone}'
    require(len(sockets)==1 and (folder/'name').read_text().strip()==f'package-{min(sockets)}',
            'CPU affinity and package mismatch')
    limit = int((folder/'max_energy_range_uj').read_text())
    require(0<=int((folder/'energy_uj').read_text())<limit,'invalid energy counter')
    return limit


def preflight(args):
    require(args.jobs>0 and 1<=args.workers<=64,'invalid build job or worker count')
    if not args.run_native:
        require(args.rapl_zone is None,'energy needs --run-native')
        return None
    require(platform.system()=='Linux' and platform.machine().lower() in ('x86_64','amd64'),
            'timing requires native Linux x86-64')
    cpus = os.sched_getaffinity(0)
    require(len(cpus)>=args.workers,'fewer allowed logical CPUs than workers')
    return package(args.rapl_zone,cpus) if args.rapl_zone is not None else None


def report(case,trial,passes,zone,fma,digest,binary,rows,*,pair=None,selector=None,reader=None):
    """Emit only complete, validated brackets. Time and package energy have separate noise checks."""
    before,middle = pair if pair else TRIALS[trial]
    require(len(rows)==9 and all(len(r)==3 for r in rows),'incomplete brackets')
    times = [[t for t,e in r] for r in rows]
    verdict,wins,spread,gain = summary(times)
    energy = [[e for t,e in r] for r in rows]
    use_energy = zone is not None
    require(all((e>0 if use_energy else e==0) for r in energy for e in r),'inconsistent energy samples')
    e_spread = saving = ''
    if use_energy:
        _,_,noise,_ = summary(energy)
        e_spread = f'{100*noise:.3f}'
        if noise<=0.03:
            saving = f'{100*median(1-v/min(a,b) for a,v,b in energy):.3f}'
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator='\n')
    header = ('control trial layout schedule workers banks down fma calls_per_arm bracket before_ns trial_ns after_ns '
              'time_spread_pct wins median_throughput_gain_pct time_verdict rapl_zone before_uj trial_uj after_uj '
              'energy_spread_pct median_package_saving_pct output_sha256 binary_sha256').split()
    if selector:
        header[7]='iq1_path'
        header.extend(selector)
    if reader:
        header[header.index('binary_sha256')]='control_binary_sha256'
        header.extend(reader)
    w.writerow(header)
    for i,(time,uj) in enumerate(zip(times,energy,strict=True),1):
        w.writerow([before,middle,case.layout,case.schedule,case.workers,case.banks,
                    'IQ1_S' if case.td==19 else 'IQ2_XXS',fma,passes,i,*time,f'{100*spread:.3f}',wins,
                    gain,verdict,zone,*(uj if use_energy else ('','','')),e_spread,saving,digest,binary,
                    *(selector or {}).values(),*(reader or {}).values()])
    return buf.getvalue()


def exercise(root,exe,env,case,*,trial=None,passes=64,zone=None,limit=None,expected=None):
    ref = None
    mode = expected
    def run(arm,timed=False):
        nonlocal ref,mode
        n = passes if timed else 0
        z = zone if timed and zone is not None else -1
        args = [index.DIRECT.get(arm,arm),case.layout,case.workers,case.banks,case.td,n,z]
        opts = lane.settings(arm,SCHEDULES[case.schedule],indices=True)
        p = sp.run([exe,*map(str,args)],cwd=root,env={**env,**opts},
                   capture_output=True,timeout=300)
        lines = p.stderr.decode(errors='replace')
        require(p.returncode!=77,'native fused IQ1_S path unavailable')
        require(p.returncode==0,'CPU call failed\n'+lines[-1024:])
        fma,ns,uj = inspect(case,arm,n,z>=0,lines.splitlines(),p.stdout)
        require(z<0 or (limit and 0<uj<limit),'energy counter range')
        require(mode in (None,fma),'inconsistent FMA modes')
        mode = fma
        if ref is None:
            ref = p.stdout
        require(p.stdout==ref,'different CPU results, padding or sentinel')
        return ns,uj

    for arm in lane.INDEX_ARMS:
        run(arm)
    print(f'PASS  calls256 {case.layout} {case.schedule} banks={case.banks} td={case.td} '
          f'workers={case.workers} FMA={mode} bytes={len(ref)} identical across five paths',file=sys.stderr)
    if not trial:
        return ''
    control,candidate = TRIALS[trial]
    binary = sha256(Path(exe).read_bytes()).hexdigest()
    samples = [[run(arm,True) for arm in (control,candidate,control)] for _ in range(9)]
    require(binary==sha256(Path(exe).read_bytes()).hexdigest(),'benchmark executable changed')
    return report(case,trial,passes,zone,mode,sha256(ref).hexdigest(),binary,samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya',type=Path,required=True)
    parser.add_argument('--llama',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run-native',choices=TRIALS,help='time nine matched brackets on an idle Linux x86-64 host')
    action.add_argument('--matrix',action='store_true',help='untimed linked lane and bank tests for CI')
    action.add_argument('--common',action='store_true',help='untimed check of 16 input-sharing patterns with both down formats')
    parser.add_argument('--require-native',action='store_true',help='reject emulation and a skipped AVX2 check')
    parser.add_argument('--schedule',choices=SCHEDULES,default='serial')
    parser.add_argument('--layout',choices=LAYOUTS,default='shared')
    parser.add_argument('--workers',type=int,default=15)
    parser.add_argument('--banks',type=int,choices=(1,4),default=4)
    parser.add_argument('--down',choices=('IQ1_S','IQ2_XXS'),default='IQ1_S')
    parser.add_argument('--passes',type=int,choices=(64,256),default=64)
    parser.add_argument('--rapl-zone',type=int,help='read the Linux package counter of this intel-rapl zone')
    args = parser.parse_args()
    limit = preflight(args)
    if args.require_native:
        require(platform.machine().lower() in ('x86_64','amd64'),'native AVX2 requires x86-64')
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(lane.TOOLS.parent),'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-calls256-') as tmp:
        root = Path(tmp).resolve()
        env = lane.build_env(root)
        base,exe = prepare(root,args,env)
        output = ''
        if args.matrix:
            mode = lane.exercise(root,exe,env,indices=True,require_native=args.require_native)
            if mode:
                for case in (Case('shared',15,4,19,'serial'),Case('distinct',1,1,19,'tickets'),
                             Case('mixed',4,1,16,'parallel'),Case('shared',4,1,16,'split'),
                             Case('fan-1',4,1,19,'tickets'),Case('fan-21',4,1,16,'serial'),
                             Case('fan-3221',4,1,19,'split')):
                    exercise(root,exe,env,case,expected=mode)
        elif args.common:
            for td in (19,16):
                for case in common_cases(td):
                    exercise(root,exe,env,case)
        else:
            case = Case(args.layout,args.workers,args.banks,19 if args.down=='IQ1_S' else 16,args.schedule)
            output = exercise(root,exe,env,case,trial=args.run_native,passes=args.passes,zone=args.rapl_zone,limit=limit)
        lane.overlay(root,lane.TRIAL,reverse=True)
        require(lane.inventory(root/'maya')==base,'incomplete source reversal')
    sys.stdout.write(output)


if __name__=='__main__':
    main()
