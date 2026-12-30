#!/usr/bin/env python3
"""Check the cost of staging IQ1_S Q8 row pointers on gfx906."""
import argparse
from collections import Counter
import sys

sys.dont_write_bytecode = True
from maya_anchor135 import require
from maya_dot_loop import _dot_graph
import maya_step273 as step
from maya_step273 import TARGETS, elf, pick

CSV = elf.DATA / 'maya-addr276.csv'
PATHS = elf.DATA / 'maya-addr276-paths.csv'
CONTROLS = {'addr276': 'step273', 'perm276': 'perm273'}
ARMS = ('step273', 'addr276', 'perm273', 'perm276')
LDS = {4: (8224, 8272), 5: (8244, 8296), 6: (8248, 8312)}


def registers(arm, n):
    return step.registers('perm273' if arm in CONTROLS else arm, n)


def setup(arm, n):
    # Instructions from the first barrier to the dot header, by wave.
    follower = 35 + 6*(n-4)
    return follower + (23 if arm in CONTROLS else 15), follower


def verify_setup(arm, n, body, pc, length, loop, *, selectors=False):
    code, edges, inside, head = _dot_graph(body, pc, length)
    bars = [i for i, (op, _, _) in enumerate(code) if op == 's_barrier']
    staged = arm in CONTROLS
    require(len(bars) == 2 and bars[1] < head, 'group barriers')
    require(loop['ds_read_b128'] == n*staged and loop['ds_read_b32'] == 8*(not selectors)+n*(not staged) and
            loop['ds_read_b64'] == 8*selectors and
            loop['global_load_dwordx4'] == 2*n*(not staged) and loop['flat_load_dwordx4'] == 2*n*staged and
            loop['global_load_dword'] == n*(not staged) and loop['flat_load_dword'] == 2+n*staged,
            'row read width or address space')
    # The only exit follows the increment of kb. The last iteration
    # takes that branch instead of falling through to the next header.
    require([j for j in inside if edges[j]-inside] == [head-1] and head in edges[head-1] and
            [op for op, _, _ in code[head-5:head]] ==
            ['v_add_u32_e32','v_cmp_le_i32_e32','s_or_b64','s_andn2_b64','s_cbranch_execz'], 'loop exit')
    for follower, expected in enumerate(setup(arm, n)):
        i, seen, ops = bars[0], set(), []
        while i != head:
            require(i not in seen and i not in inside and edges[i], 'unexpected setup path')
            seen.add(i)
            op = code[i][0]
            ops.append(op)
            if len(edges[i]) == 1:
                i, = edges[i]
            elif follower and len(ops) == 3:
                # Waves 1 to 3 have no active lanes for the group entry load.
                require(op == 's_cbranch_execz', 'missing producer mask')
                i, = edges[i]-{i+1}
            else:
                require(i+1 in edges[i], 'expected grouped fallthrough')
                i += 1
        writes = [] if follower else ['ds_write_b32', 'ds_write_b128' if staged else 'ds_write_b32']
        require(len(ops) == expected and ops.count('s_barrier') == 2 and ops.count('s_waitcnt') == 2-follower and
                ops.count('global_load_dword') == 1-follower and
                [op for op in ops if op.startswith('ds_write')] == writes, 'grouped setup')


def compare(tool, first, second, arm):
    return step.compare_pair(tool, first, second, arm, CONTROLS[arm], registers, lds=LDS, inspect=verify_setup)


def verify_images(root, cc, env, original, candidate, left, right, obj, *, arm):
    step.verify_pair(root, cc, env, original, candidate, left, right, obj, arm, CONTROLS[arm], compare, load)


def check(rows, paths):
    keys = [(a, n) for a in ARMS for n in TARGETS.values()]
    step.check_gate(rows, paths, keys, registers, ARMS)
    kernels, base = step.load()
    for data, prior in ((rows, kernels), (paths, base)):
        require([r for r in data if r['arm'] not in CONTROLS] ==
                [r for r in prior if r['arm'] in CONTROLS.values()], 'earlier control drift')
    for r in rows:
        arm, n = r['arm'], r['capacity']
        require(r['lds_bytes'] == LDS[n][arm in CONTROLS], 'row storage')
        if arm in CONTROLS:
            prev = next(p for p in kernels if p['arm'] == CONTROLS[arm] and p['capacity'] == n)
            for key in ('code_bytes', 'instructions', 'loop_instructions', 'waits', 'loop_waits'):
                require(r[key] < prev[key], 'expected smaller '+key)
            require(r['normalized_sha256'] != prev['normalized_sha256'], 'unchanged target')
    for r in paths:
        arm = r['arm']
        if arm in CONTROLS:
            prev = next(p for p in base if p['arm'] == CONTROLS[arm] and
                        (p['capacity'], p['live']) == (r['capacity'], r['live']))
            require(r['instructions_max'] < prev['instructions_min'] and r['waits_max'] <= prev['waits_min'],
                    'expected shorter path')


def load():
    rows, paths = step.read(CSV), step.read(PATHS)
    check(rows, paths)
    return rows, paths


def weighted():
    return step.weight_paths(load()[1], ARMS)


def windows():
    # A 5120-wide row uses five visits at a stride of 32 Q8 blocks.
    counts = Counter()
    for r in pick.workload():
        n = r['capacity']
        for live in range(1, n+1):
            counts[n, live] += r[f'live_{live}']
    paths = {(r['arm'], r['capacity'], r['live']): r for r in load()[1]}
    for arm in ARMS:
        for scope in ('one', 'full', 'all'):
            groups = prefix = body = waits = 0
            for (n, live), freq in counts.items():
                if (scope == 'one' and live != 1) or (scope == 'full' and live != n):
                    continue
                leader, follower = setup(arm, n)
                path = paths[arm, n, live]
                groups += freq
                prefix += freq*(leader+3*follower)
                body += freq*4*5*path['instructions_min']
                waits += freq*(2+3+4*5*path['waits_min'])
            yield dict(arm=arm, scope=scope, groups=groups, setup=f'{prefix/groups:.3f}',
                       loop=f'{body/groups:.3f}', instructions=f'{(prefix+body)/groups:.3f}',
                       waits=f'{waits/groups:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', action='store_true', help='include grouped setup and all five iterations')
    sys.stdout.write(pick.to_csv(list(windows()) if parser.parse_args().window else weighted()))
