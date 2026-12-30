#!/usr/bin/env python3
"""Read one complete DeepSeek paired timing capture or test the host recorder offline."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
from typing import NamedTuple

sys.dont_write_bytecode = True
from maya_cache_replay import COSTS, IQ1, IQ2, require
from maya_startup155 import inspect, Invalid

MAX_NS = 60_000_000_000


class Row(NamedTuple):
    fmt: int
    width: int
    entries: int
    pulls: int
    reuse: int
    count: int
    picks: int
    cpu: int
    transfer: int
    overlap: int
    span: int
    cpu_last: int
    transfer_last: int

    def check(self):
        f,w,c,s,reuse,n,p,cpu,link,both,span,cl,tl = self
        require(f in (1,2) and 1 <= w <= 16 and c+s > 0 and c+s <= 6*w and s <= 16 and
                0 < n < 2**32 and reuse in (0,1), 'invalid group')
        require((c+reuse)*n <= p <= min(6*w-s,c*min(w,8))*n and (reuse or p == c*n),
                'inconsistent CPU rows')
        for jobs,ns in ((c,cpu),(s,link)):
            require(n <= ns <= n*MAX_NS if jobs else ns == 0, 'invalid lane duration')
        require(both <= min(cpu,link) and cpu+link-both <= span <= 2*n*MAX_NS and cl+tl <= n,
                'inconsistent overlap or completion counts')
        if not (c and s):
            require(cl+tl == 0 and span == cpu+link, 'unexpected second lane')
        else:
            require(cpu-both >= cl and link-both >= tl and both >= n-cl-tl,
                    'impossible last completion or tie')
            if n == 1:
                require((not both or span == cpu+link-both) and (cl or tl or both == min(cpu,link)),
                        'inconsistent single observation')


class End(NamedTuple):
    visits: int
    empty: int
    excluded: int
    pending: int
    invalid: int
    rows: int


def parse(lines):
    started = False
    end = None
    data = []
    for line in lines:
        if 'cost230_' not in line:
            continue
        line = line.rstrip('\r\n')
        require(end is None and line.startswith('cost230_'), 'damaged or repeated capture')
        if not started:
            require(line == 'cost230_begin 1', 'missing start or wrong version')
            started = True
            continue
        name,*values = line.split(' ')
        require(all(re.fullmatch(r'0|[1-9][0-9]{0,19}',v) and int(v)<2**64 for v in values),
                'invalid counter')
        if name == 'cost230_end':
            require(len(values)==len(End._fields), 'damaged footer')
            end = End(*map(int,values))
        else:
            require(name=='cost230_row' and len(values)==len(Row._fields), 'damaged row')
            r = Row(*map(int,values))
            r.check()
            require(not data or data[-1][:5] < r[:5], 'duplicate or unordered group')
            data.append(r)
    require(end and 0 < end.visits < 2**32 and not end.invalid and end.pending <= 1 and
            end.rows == len(data) and sum(r.count for r in data)+end.empty+end.excluded+end.pending == end.visits,
            'missing, invalid or inconsistent footer')
    require({r.fmt for r in data if r.entries and r.pulls} == {1,2},'missing paired format coverage')
    return data,end


def report(rows, out):
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow(['down','width','cpu_entries','pulls','cpu_reuse','samples','cpu_picks',
                     'mean_cpu_us','mean_transfer_us','mean_overlap_us','mean_span_us',
                     'cpu_last','transfer_last','cpu_us_per_entry_after_setup','transfer_us_per_pull_after_setup'])
    for r in rows:
        blob = IQ1 if r.fmt==1 else IQ2
        _,oc,_,op,_ = COSTS[blob]
        cpu,link,both,span = [value/(1000*r.count) for value in (r.cpu,r.transfer,r.overlap,r.span)]
        writer.writerow(['IQ1_S' if r.fmt==1 else 'IQ2_XXS', *r[1:7],
                         *(f'{x:.3f}' for x in (cpu,link,both,span)),r.cpu_last,r.transfer_last,
                         f'{(cpu-oc)/r.entries:.3f}' if r.entries and not r.reuse else '',
                         f'{(link-op)/r.pulls:.3f}' if r.pulls else ''])


def capture(path):
    with path.open(errors='replace') as stream:
        require(not inspect(stream).timeout, 'transfer timing fallback')
        stream.seek(0)
        data, footer = parse(stream)
    print('cost230',footer,file=sys.stderr)
    return data


def fixture(maya, sanitize):
    from maya_cpu_offline import TOOLS, public_tree, slice_code
    from maya_hip_build import build_env
    from maya_prepare import TRIALS, inventory, overlay, patch
    with tempfile.TemporaryDirectory(prefix='maya-cost-') as name:
        root = Path(name).resolve()
        env = build_env(root)
        path, _ = public_tree(root,maya.resolve(),env,False)
        patch(root,'maya-rounds142.patch')
        original = inventory(root/'maya')
        old = path.read_text()
        trial = TRIALS['cost230']
        overlay(root,trial)
        source = path.read_text()
        # The gate must remove every edit, including the recorder declaration.
        require(re.sub(r'^#if DS4_TEST_COST230 == 1\n.*?^#endif\n','',source,flags=re.M|re.S) == old,
                'unexpected change in control')
        require(source.count('now_ms()') == old.count('now_ms()') and
                source.count('ln_pool->wait()') == old.count('ln_pool->wait()') and
                source.count('std::chrono::steady_clock::now().time_since_epoch()') >= 1,
                'review clocks or worker wait')
        def check_order(start,end,*sites):
            part = slice_code(source,start,end)
            idx = [part.index(s) for s in sites]
            require(idx == sorted(set(idx)), 'timing hook order')
        check_order('    void serve_lane() {','    // ---- the decode path',
                    'cost_log230.start();','const double tc = now_ms();','lt.c_ms = now_ms() - tc;',
                    'cpu_begin230 = tc;', '!= misses0) lt.warm = false;', 'cpu_warm230 = lt.warm;',
                    'if (T > 1 && nslots !=', 'if (lc >= 0) lane_answer(', 'cost_log230.record(',
                    '*) lane_done = next;', 'cost_log230.finish();')
        check_order('    unsigned lane_wait() {','    void lane_publish(',
                    'ln_pool->wait();','cost_log230.complete(', 'ln_job.n = 0;')
        require('C.fmt230 = iq2 ? 2 : 1;' in source and 'lt.n_cpu ? cpu_warm230 : lt.warm' in source,
                'wrong format or warm marker')
        for file, start in [('answer','                if (cost_log230.enabled &&'),
                            ('complete','        if (cost_log230.pending.seq)')]:
            (root/(file+'.inc')).write_text(slice_code(source,start,'\n#endif')+'\n')
        overlay(root,trial,reverse=True)
        require(inventory(root/'maya') == original, 'source rollback failed')
        flags = ['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',
                 '-fno-omit-frame-pointer'] if sanitize else ['-O2']
        exe = root/'cost'
        sp.run([os.environ.get('CXX','c++'),'-std=c++20','-Wall','-Wextra','-Werror',
                *flags,'-I',root,TOOLS/'maya_cost230.cpp','-o',exe],cwd=root,env=env,check=True)
        for setting in ('0','10','1'):
            run = sp.run([exe],cwd=root,env=dict(env,DS4_TEST_COST230=setting),
                         text=True,capture_output=True,timeout=60)
            require(run.returncode==0,'timing fixture failed\n'+run.stderr[:500])
            if setting != '1':
                require(not run.stdout and not run.stderr,'output with observer off')
                continue
            rows,end = parse(run.stderr.splitlines())
            require(run.stdout.strip() == f'{end.visits} {len(rows)}' and end.empty==1 and end.excluded==2 and
                    end.pending==1, 'coverage or final transfer')
            print(f'PASS  {len(rows)} timing groups, {end.visits} visits, exact reversal and silent control')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya',type=Path)
    source.add_argument('--log',type=Path)
    parser.add_argument('--sanitize',action='store_true')
    opt = parser.parse_args()
    if opt.maya:
        fixture(opt.maya,opt.sanitize)
    else:
        if opt.sanitize:
            parser.error('--sanitize requires --maya')
        report(capture(opt.log),sys.stdout)


if __name__ == '__main__':
    try:
        main()
    except (ValueError,Invalid) as exc:
        sys.exit(f'cost230: {exc}')
