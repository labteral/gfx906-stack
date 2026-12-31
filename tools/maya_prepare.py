#!/usr/bin/env python3
"""Prepare one controlled Maya HIP trial from two pinned local Git objects.

No network, model access, installation, service changes or engine execution.
--check tests all patch combinations in a temporary directory.
--trial NAME --out NEW prepares one isolated tree and a machine-readable plan.
--verify DIR or --build DIR rechecks the prepared files before using them.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, PIN, require
from maya_cpu_offline import LLAMA, public_tree, unpack
from maya_hip_build import build_env

BASE = ('maya-plan105.patch', 'maya-cache123.patch', 'maya-rank131.patch', 'maya-rounds142.patch')
HEADER = 'maya_policy_cpu.hpp'
COMMON = dict(DS4_TEST_PLAN105='1', DS4_TEST_CACHE123='1', DS4_TEST_ROUNDS142='1',
              DS4_RECENT_FIT='1', DS4_RECENT='384', DS4_LAND='1', DS4_RECENT_PRESEED='0',
              DS4_STREAM_WIN='1', DS4_STREAM_ZC='1', DS4_DRAFT_VRAM='32',
              MAYA_DS4_LOAD_THREADS='1', MAYA_DS4_LOAD_INTERLEAVE='0',
              MAYA_DS4_PIN_BY_NEED='1', DS4_STREAM_THREADS='1', DS4_STREAM_TOKEN_AB='0',
              DS4_LANE_CAL='none', DS4_LANE_CHECK='1', MAYA_DS4_FLOW_COPY_DMA='0',
              DS4_ATTN_F16_OUT='0', MAYA_DS4_DRAFT_COST='0', MAYA_DS4_RESTORE_TAIL_AUTO='0',
              MAYA_DS4_SFX_EXT='0', MAYA_DS4_SLOT_KEEP='1')
TABLE_BYTES = 40 * 385 * 384 * 2
UNITS = {f'ds4_{name}.cu' for name in ('model', 'kernels', 'vision', 'gguf', 'iq', 'lt', 'peer_calibrate')} | {
    f'ds4_{name}.cpp' for name in ('main', 'gguf_cpu', 'iq_cpu', 'fitq_cpu', 'lane_parity',
                                   'host_ar', 'packinfo', 'part_net', 'fitq_stub')}


@dataclass(frozen=True)
class Trial:
    patch: str
    switch: str
    language: str = ''
    # A runtime switch can compare both arms with one compiled executable.
    runtime: bool = True
    extra: tuple = ()
    include: str = ''
    prerequisites: tuple = ()
    shared_hip: tuple = ()
    shared_cxx: tuple = ()
    extra_headers: tuple = ()

    def headers(self):
        return (self.include, *self.extra_headers) if self.include else self.extra_headers

    def flags(self, arm, lang):
        shared = self.shared_hip if lang == 'HIP' else self.shared_cxx if lang == 'CXX' else ()
        fixed = ['-D' + name + '=1' for name in shared]
        if lang not in self.language.split('+') or (arm == 'control' and not self.runtime):
            return fixed
        return fixed + ['-D' + self.switch + '=1']

    def settings(self, arm):
        env = {**COMMON, **dict(self.extra)}
        if self.runtime:
            env[self.switch] = '1' if arm == 'trial' else '0'
        return env


# HIP leaves one_gpu_path() off. own_nt() checks the separate IQ1_S row
# switch before the AVX2 choice on Broadwell, including single-position calls.
COPY_SETTINGS = (('DS4_IQ1S_ROWS','1'),('DS4_IQ_OWN','1'),('DS4_IQ_AVX2','1'),('DS4_FAST_IQ1S','0'))
IQ2_SETTINGS = (*COPY_SETTINGS, ('DS4_IQ_GATHER','0'), ('DS4_FAST_IQ2XXS','0'))
COPY_TRIALS = {
    'planes233': Trial('maya-planes233.patch','DS4_TEST_PLANES233','CXX+HIP',
                       extra=COPY_SETTINGS,include='maya_planes232.hpp'),
    'tile238': Trial('maya-tile238.patch','DS4_TEST_PLANES233','CXX+HIP',
                     extra=COPY_SETTINGS,include='maya_tile236.hpp',prerequisites=('maya-planes233.patch',)),
    'pack239': Trial('maya-pack239.patch','DS4_TEST_PLANES233','CXX+HIP',
                     extra=COPY_SETTINGS,include='maya_tile236.hpp',
                     prerequisites=('maya-planes233.patch','maya-tile238.patch')),
    'line247': Trial('maya-line247.patch','DS4_TEST_PLANES233','CXX+HIP',
                     extra=COPY_SETTINGS,include='maya_tile236.hpp',
                     prerequisites=('maya-planes233.patch','maya-tile238.patch')),
    'trit282': Trial('maya-trit282.patch','DS4_TEST_PLANES233','CXX+HIP',
                     extra=COPY_SETTINGS,include='maya_tile236.hpp',extra_headers=('maya_trit281.hpp',),
                     prerequisites=('maya-planes233.patch','maya-tile238.patch')),
}

BUILD_LAYOUTS = {'tile242':'tile238','pack242':'pack239'}
READ_LAYOUTS = {'tile286':'tile238','line286':'line247','trit286':'trit282'}
# A control identifies an executable. A copy base identifies the on-disk mask.
READER_CONTROLS = {**READ_LAYOUTS, 'duo290':'tile286'}
COPY_BASES = {**BUILD_LAYOUTS, **READ_LAYOUTS, 'duo290':'tile238', 'cap304':'tile238'}
for name,base in BUILD_LAYOUTS.items():
    reader = COPY_TRIALS[base]
    COPY_TRIALS[name] = Trial('maya-build242.patch','DS4_TEST_BUILD242','CXX',
                              extra=(*COPY_SETTINGS,('DS4_TEST_PLANES233','1')),
                              include=reader.include,prerequisites=(*reader.prerequisites,reader.patch),
                              shared_hip=(reader.switch,),shared_cxx=(reader.switch,))

for name,base in READ_LAYOUTS.items():
    reader = COPY_TRIALS[base]
    COPY_TRIALS[name] = Trial('maya-read286.patch','DS4_TEST_READ286','CXX',runtime=False,
                              extra=(*COPY_SETTINGS,('DS4_TEST_PLANES233','1')),
                              include=reader.include,extra_headers=reader.extra_headers,
                              prerequisites=(*reader.prerequisites,reader.patch),
                              shared_hip=(reader.switch,),shared_cxx=(reader.switch,))

prior = COPY_TRIALS['tile286']
COPY_TRIALS['duo290'] = Trial('maya-duo290.patch','DS4_TEST_DUO290','CXX',runtime=False,
                              extra=prior.extra,include=prior.include,
                              prerequisites=(*prior.prerequisites,prior.patch),
                              shared_hip=prior.shared_hip,shared_cxx=(*prior.shared_cxx,prior.switch))

prior = COPY_TRIALS['duo290']
COPY_TRIALS['cap304'] = Trial('maya-cap304.patch','DS4_TEST_CAP304','HIP',
                              extra=prior.extra,include=prior.include,extra_headers=('maya_cap304.hpp',),
                              prerequisites=(*prior.prerequisites,prior.patch),
                              shared_hip=prior.shared_hip,shared_cxx=(*prior.shared_cxx,prior.switch))

AUTO265 = {'iq2v265':1, 'signs265':2, 'width265':3}
TRIALS = {
    **{name: Trial('maya-auto265.patch','DS4_TEST_'+name.upper(),include='maya_signs263.hpp',
                   shared_cxx=('DS4_TEST_AUTO265',),
                   extra=(('DS4_IQ1S_ROWS','1'),('DS4_TEST_AUDIT265','1'),
                          *(('DS4_TEST_'+other.upper(),'0') for other in AUTO265 if name!=other)))
       for name in AUTO265},
    'xq134': Trial('maya-xq134.patch', 'DS4_TEST_XQ134',
                   extra=(('DS4_CPU_FLOW', '1'), ('MAYA_DS4_LANE_XQ', '1'), ('MAYA_DS4_LANE_PAR_QUANT', '0'))),
    'anchor135': Trial('maya-anchor135.patch', 'DS4_TEST_ANCHOR135'),
    'rewrite186': Trial('maya-rewrite186.patch', 'DS4_TEST_REWRITE186', 'CXX',
                        extra=(('DS4_TEST_ANCHOR135', '1'), ('DS4_TEST_REWRITE186_AUDIT', '1')),
                        include='maya_rewrite186.hpp', prerequisites=('maya-anchor135.patch',)),
    'hblock': Trial('maya_cpu_hblock.patch', 'DS4_TEST_CPU_HBLOCK', extra=(('DS4_CPU_FLOW', '1'),)),
    'quant311': Trial('maya-quant311.patch', 'DS4_TEST_QUANT311', 'CXX'),
    'workers317': Trial('maya-workers317.patch', 'DS4_TEST_WORKERS317', 'CXX+HIP',
                        extra=(('DS4_CPU_FLOW', '1'),), include='maya_workers317.hpp'),
    'bands313': Trial('maya-bands313.patch', 'DS4_TEST_BANDS313',
                      extra=(('DS4_CPU_FLOW','1'),('DS4_TEST_BANDS313_AUDIT','0'))),
    'queue169': Trial('maya-queue169.patch', 'DS4_TEST_QUEUE169',
                      extra=(('DS4_CPU_FLOW', '1'), ('DS4_TEST_QUEUE169_AUDIT', '0'))),
    'inline174': Trial('maya-inline174.patch', 'DS4_TEST_INLINE174',
                       extra=(('DS4_TEST_INLINE174_AUDIT', '0'),)),
    'ack177': Trial('maya-ack177.patch', 'DS4_TEST_ACK177', 'HIP',
                    extra=(('DS4_TEST_ACK177_AUDIT', '0'),)),
    'split193': Trial('maya-split193.patch', 'DS4_TEST_SPLIT193', 'HIP',
                      extra=(('DS4_TEST_SPLIT193_AUDIT', '0'),)),
    'resident209': Trial('maya-resident209.patch', 'DS4_TEST_RESIDENT209', 'HIP',
                         extra=(('DS4_TEST_RESIDENT209_AUDIT', '0'),)),
    'flags178': Trial('maya-flags178.patch', 'DS4_TEST_FLAGS178', 'HIP', False),
    **{name: Trial(f'maya-{name}.patch', 'DS4_TEST_' + name.upper(), 'HIP', False,
                   prerequisites=('maya-flags178.patch',), shared_hip=('DS4_TEST_FLAGS178',))
       for name in ('nap227', 'bank228')},
    'ring213': Trial('maya-ring213.patch', 'DS4_TEST_RING213', 'HIP', False),
    'lifetime214': Trial('maya-lifetime214.patch', 'DS4_TEST_LIFETIME214', 'HIP', False),
    'light223': Trial('maya-light223.patch', 'DS4_TEST_LIGHT223', 'HIP', False),
    'scratch224': Trial('maya-scratch224.patch', 'DS4_TEST_SCRATCH224', 'HIP', False),
    'limit225': Trial('maya-limit225.patch', 'DS4_TEST_LIMIT225', 'HIP', False),
    'pair179': Trial('maya-pair179.patch', 'DS4_TEST_PAIR179',
                     extra=(('DS4_CPU_FLOW', '1'), ('DS4_TEST_PAIR179_AUDIT', '0'))),
    'sum204': Trial('maya-sum204.patch', 'DS4_TEST_SUM204',
                    extra=(('DS4_CPU_FLOW', '1'), ('DS4_TEST_SUM204_AUDIT', '0'))),
    'next184': Trial('maya-next184.patch', 'DS4_TEST_NEXT184', 'HIP',
                     extra=(('DS4_AHEAD', '1'), ('DS4_AHEAD_EXTRA', '0'), ('DS4_TEST_NEXT184_AUDIT', '1')),
                     include='maya_next184.hpp'),
    'vote138': Trial('maya-vote138.patch', 'DS4_TEST_VOTE138', include=HEADER),
    'even161': Trial('maya-even161.patch', 'DS4_TEST_EVEN161', extra=(('DS4_TEST_EVEN161_AUDIT', '1'),)),
    'iq1': Trial('maya_iq1_single.patch', 'DS4_TEST_IQ1_SINGLE', 'CXX', False, COPY_SETTINGS),
    'signs263': Trial('maya-signs263.patch', 'DS4_TEST_SIGNS263', 'CXX',
                      extra=(*IQ2_SETTINGS, ('DS4_TEST_IQ2V263','0')), include='maya_signs263.hpp'),
    'iq2v263': Trial('maya-signs263.patch', 'DS4_TEST_IQ2V263',
                     extra=(*IQ2_SETTINGS, ('DS4_TEST_SIGNS263','0')), include='maya_signs263.hpp',
                     shared_cxx=('DS4_TEST_SIGNS263',)),
    'pair248': Trial('maya-pair248.patch','DS4_TEST_PAIR248','CXX+HIP',
                     extra=COPY_SETTINGS,include='maya_pair248.hpp'),
    'stage251': Trial('maya-stage251.patch','DS4_TEST_STAGE251','CXX',
                      extra=COPY_SETTINGS,include='maya_pair248.hpp',prerequisites=('maya-pair248.patch',),
                      shared_cxx=('DS4_TEST_PAIR248',),shared_hip=('DS4_TEST_PAIR248',)),
    'index259': Trial('maya-index259.patch','DS4_TEST_INDEX259','CXX',
                      extra=COPY_SETTINGS,include='maya_pair248.hpp',
                      prerequisites=('maya-pair248.patch','maya-stage251.patch'),
                      shared_cxx=('DS4_TEST_PAIR248',),shared_hip=('DS4_TEST_PAIR248',)),
    'share253': Trial('maya-share253.patch','DS4_TEST_SHARE253',
                      extra=(*COPY_SETTINGS,('DS4_TEST_STAGE251','1')),include='maya_pair248.hpp',
                      prerequisites=('maya-pair248.patch','maya-stage251.patch'),
                      shared_cxx=('DS4_TEST_PAIR248','DS4_TEST_STAGE251'),shared_hip=('DS4_TEST_PAIR248',)),
    'q6140': Trial('maya-q6-140.patch', 'DS4_TEST_Q6140', 'HIP'),
    **{f'scope158-{scope}': Trial('maya-scope158.patch', 'DS4_TEST_Q6140', 'HIP',
                                 extra=(('DS4_TEST_Q6140_SCOPE', scope),),
                                 prerequisites=('maya-q6-140.patch',)) for scope in ('wo_b', 'wq_b')},
    'row162': Trial('maya-row162.patch', 'DS4_TEST_Q6140', 'HIP',
                    extra=(('DS4_TEST_Q6140_SCOPE', 'wo_b_row162'),),
                    prerequisites=('maya-q6-140.patch', 'maya-scope158.patch')),
    'row165': Trial('maya-row165.patch', 'DS4_TEST_Q6140', 'HIP',
                    extra=(('DS4_TEST_Q6140_SCOPE', 'wq_b_row165'),),
                    prerequisites=('maya-q6-140.patch', 'maya-scope158.patch')),
    'triple141': Trial('maya-triple141.patch', 'DS4_TEST_TRIPLE141', 'HIP', False),
    'triple178': Trial('maya-triple141.patch', 'DS4_TEST_TRIPLE141', 'HIP', False,
                       prerequisites=('maya-flags178.patch',), shared_hip=('DS4_TEST_FLAGS178',)),
    'burst302': Trial('maya-burst302.patch', 'DS4_TEST_BURST302', 'HIP', False,
                      prerequisites=('maya-flags178.patch', 'maya-triple141.patch'),
                      shared_hip=('DS4_TEST_FLAGS178', 'DS4_TEST_TRIPLE141')),
    'gate143': Trial('maya-ne143.patch', 'DS4_TEST_NE143', 'HIP', extra=(('DS4_TEST_NE143_DOWN', '0'),)),
    'lane145': Trial('maya-lane145.patch', 'DS4_TEST_LANE145', 'HIP', False),
    'route190': Trial('maya-route190.patch', 'DS4_TEST_ROUTE190', 'HIP', False),
    'dpp195': Trial('maya-dpp195.patch', 'DS4_TEST_DPP195', 'HIP', False,
                    prerequisites=('maya-route190.patch',)),
    'finite191': Trial('maya-finite191.patch', 'DS4_TEST_FINITE191', 'HIP', False),
    'attn199': Trial('maya-attn199.patch', 'DS4_TEST_ATTN199', 'HIP', False),
    'shape200': Trial('maya-shape200.patch', 'DS4_TEST_SHAPE200', 'HIP', False),
    'hot202': Trial('maya-hot202.patch', 'DS4_TEST_HOT202', 'HIP', False,
                    prerequisites=('maya-shape200.patch',)),
    'dual203': Trial('maya-dual203.patch', 'DS4_TEST_DUAL203', 'HIP', False),
    'six149': Trial('maya-six149.patch', 'DS4_TEST_SIX149', 'HIP', False),
    'live152': Trial('maya-live152.patch', 'DS4_TEST_LIVE152', 'HIP', False),
    'perm255': Trial('maya-perm255.patch', 'DS4_TEST_PERM255', 'HIP', False),
    'sign269': Trial('maya-sign269.patch', 'DS4_TEST_SIGN269', 'HIP', False),
    'pick271': Trial('maya-pick271.patch', 'DS4_TEST_PICK271', 'HIP', False),
    'stop272': Trial('maya-stop272.patch', 'DS4_TEST_STOP272', 'HIP', False),
    **{name: Trial('maya-down293.patch', switch, 'HIP', False,
                   prerequisites=('maya-stop272.patch',), shared_hip=('DS4_TEST_STOP272',))
       for name, switch in [('down293-8k', 'DS4_TEST_DOWN293_8K'), ('down293', 'DS4_TEST_DOWN293')]},
    'code294': Trial('maya-code294.patch', 'DS4_TEST_CODE294', 'HIP', False, include='maya-code294.cuh',
                     prerequisites=('maya-stop272.patch', 'maya-down293.patch'),
                     shared_hip=('DS4_TEST_STOP272', 'DS4_TEST_DOWN293_8K')),
    'grid296': Trial('maya-grid296.patch', 'DS4_TEST_GRID296', 'HIP', False, include='maya-code294.cuh',
                     prerequisites=('maya-stop272.patch', 'maya-down293.patch', 'maya-code294.patch'),
                     shared_hip=('DS4_TEST_STOP272', 'DS4_TEST_DOWN293_8K', 'DS4_TEST_CODE294')),
    'step273': Trial('maya-step273.patch', 'DS4_TEST_STEP273', 'HIP', False),
    'perm273': Trial('maya-step273.patch', 'DS4_TEST_STEP273', 'HIP', False,
                     prerequisites=('maya-perm255.patch',), shared_hip=('DS4_TEST_PERM255',)),
    'addr276': Trial('maya-addr276.patch', 'DS4_TEST_ADDR276', 'HIP', False,
                     prerequisites=('maya-step273.patch',), shared_hip=('DS4_TEST_STEP273',)),
    'perm276': Trial('maya-addr276.patch', 'DS4_TEST_ADDR276', 'HIP', False,
                     prerequisites=('maya-perm255.patch', 'maya-step273.patch'),
                     shared_hip=('DS4_TEST_PERM255', 'DS4_TEST_STEP273')),
    **{name: Trial('maya-perm292.patch', 'DS4_TEST_' + switch, 'HIP', False,
                   prerequisites=('maya-perm255.patch', 'maya-step273.patch', 'maya-addr276.patch'),
                   shared_hip=('DS4_TEST_PERM255', 'DS4_TEST_STEP273', 'DS4_TEST_ADDR276'))
       for name, switch in [('perm292-fill', 'FILL292'), ('perm292', 'PERM292')]},
    'gate295': Trial('maya-gate295.patch', 'DS4_TEST_GATE295', 'HIP', False, include='maya-code294.cuh',
                     prerequisites=('maya-perm255.patch', 'maya-step273.patch', 'maya-addr276.patch',
                                    'maya-perm292.patch'),
                     shared_hip=('DS4_TEST_PERM255', 'DS4_TEST_STEP273', 'DS4_TEST_ADDR276', 'DS4_TEST_FILL292')),
    'cap297': Trial('maya-cap297.patch', 'DS4_TEST_CAP297', 'HIP', False, include='maya-code294.cuh',
                    prerequisites=('maya-perm255.patch', 'maya-step273.patch', 'maya-addr276.patch',
                                   'maya-perm292.patch', 'maya-gate295.patch'),
                    shared_hip=('DS4_TEST_PERM255', 'DS4_TEST_STEP273', 'DS4_TEST_ADDR276',
                                'DS4_TEST_FILL292', 'DS4_TEST_GATE295')),
    'fold258': Trial('maya-fold258.patch', 'DS4_TEST_FOLD258', 'HIP', False),
    'group261': Trial('maya-group261.patch', 'DS4_TEST_GROUP261', 'HIP', extra=(('DS4_TEST_PAR261', '0'),)),
    'parallel261': Trial('maya-group261.patch', 'DS4_TEST_PAR261', extra=(('DS4_TEST_GROUP261', '0'),),
                         shared_hip=('DS4_TEST_GROUP261',)),
    'gate258': Trial('maya-fold258.patch', 'DS4_TEST_GATE258', 'HIP', False),
    'down258': Trial('maya-fold258.patch', 'DS4_TEST_DOWN258', 'HIP', False),
    'wave222': Trial('maya-wave222.patch', 'DS4_TEST_WAVE222', 'HIP', False,
                     prerequisites=('maya-live152.patch',)),
    'groups153': Trial('maya-groups153.patch', 'DS4_TEST_GROUPS153', 'HIP'),
    'origin147': Trial('maya-origin147.patch', 'DS4_TEST_ORIGIN147', 'CXX'),
    'sample150': Trial('maya-sample150.patch', 'DS4_TEST_SAMPLE150', 'CXX+HIP'),
    'ticks226': Trial('maya-ticks226.patch', 'DS4_TEST_SAMPLE150', 'CXX+HIP',
                      prerequisites=('maya-sample150.patch',)),
    'cost230': Trial('maya-cost230.patch', 'DS4_TEST_COST230', 'HIP', include='maya_cost230.hpp'),
    **COPY_TRIALS,
    'width156': Trial('maya-width156.patch', 'DS4_TEST_WIDTH156', 'CXX'),
    'bonus166': Trial('maya-bonus166.patch', 'DS4_TEST_BONUS166', 'HIP',
                      extra=(('DS4_TEST_BONUS166_AUDIT', '0'),)),
    'point167': Trial('maya-point167.patch', 'DS4_TEST_POINT167', 'HIP',
                      extra=(('DS4_TEST_POINT167_AUDIT', '0'),)),
    'pack206': Trial('maya-pack206.patch', 'DS4_TEST_PACK206', extra=(('DS4_TEST_PACK206_AUDIT', '0'),)),
    'mask208': Trial('maya-mask208.patch', 'DS4_TEST_MASK208', extra=(('DS4_TEST_MASK208_AUDIT', '0'),)),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    """Cover every regular source and relative name, ignoring mtimes and paths to the build."""
    require(folder.is_dir() and not folder.is_symlink(), 'missing or redirected source directory')
    result = hashlib.sha256()
    for path in sorted(folder.rglob('*')):
        require(not path.is_symlink(), 'unexpected source symlink')
        if not path.is_dir():
            require(path.is_file(), 'unexpected source type')
            result.update(path.relative_to(folder).as_posix().encode() + b'\0' + bytes.fromhex(digest(path)))
    return result.hexdigest()


def patch(root, name, reverse=False):
    env = build_env(root)
    env.update(GIT_CEILING_DIRECTORIES=str(root), GIT_NO_REPLACE_OBJECTS='1')
    sp.run(['git', 'apply', '--no-index', '--whitespace=error', *(['-R'] if reverse else []), HERE / name],
           env=env, cwd=root / 'maya', check=True)


def export(root, maya, llama):
    env = build_env(root)
    env.update(GIT_CEILING_DIRECTORIES=str(root), GIT_NO_REPLACE_OBJECTS='1')
    for repo, pin in ((maya, PIN), (llama, LLAMA)):
        ref = sp.check_output(['git', '-C', repo, 'rev-parse', '--verify', pin + '^{commit}'], env=env, text=True)
        require(ref.strip() == pin, 'commit mismatch')
    public_tree(root, maya, env, True)
    version = (root / 'maya/third_party/ggml/VERSION.txt').read_text().split()[0]
    require(version == LLAMA, 'ggml revision mismatch')
    unpack(llama, LLAMA, root / 'llama.cpp', env, 'ggml', 'cmake', 'LICENSE')
    patch(root, BASE[-1])


def overlay(root, trial, reverse=False):
    headers = [(HERE / name, root / 'maya/src/ds4' / name) for name in trial.headers()]
    if not reverse:
        require(all(not dest.exists() for _,dest in headers), 'pilot header already present')
        for src,dest in headers:
            shutil.copyfile(src, dest)
    series = (*trial.prerequisites, trial.patch)
    for name in (reversed(series) if reverse else series):
        patch(root, name, reverse)
    if reverse:
        # A follow-up patch can change the copied header as well as Maya.
        require(all(digest(dest)==digest(src) for src,dest in headers), 'unexpected pilot header')
        for _,dest in headers:
            dest.unlink()


def plan(root, name):
    trial = TRIALS[name]
    required = {'DS4_TEST_RANK131': TABLE_BYTES}
    if name in COPY_TRIALS:
        required['DS4_TEST_PLANES233_FILE'] = 8+40*384
    files = ['maya_prepare.py', *BASE, *trial.prerequisites, trial.patch, *trial.headers()]
    builds, arms = {}, {}
    for arm in ('control', 'trial'):
        flavor = 'shared' if trial.runtime else arm
        builds[flavor] = {lang: trial.flags(arm, lang) for lang in ('CXX', 'HIP')}
        arms[arm] = dict(build=flavor, environment=trial.settings(arm))
    return dict(schema=1, trial=name, maya=PIN, llama_cpp=LLAMA, target='gfx906',
                sources={p: inventory(root / p) for p in ('maya', 'llama.cpp')},
                inputs={p: digest(HERE / p) for p in files}, builds=builds, arms=arms,
                order=['control', 'trial', 'control'], required_local_file=required)


def encoded(obj):
    return json.dumps(obj, indent=2, sort_keys=True) + '\n'


def verify(root):
    raw = (root / 'plan.json').read_text()
    spec = plan(root, json.loads(raw)['trial'])
    require(raw == encoded(spec), 'modified sources, patch inputs or trial plan')
    return spec


def prepare(root, maya, llama, name):
    # mkdir is exclusive. Never replace or clean an existing output tree.
    require(not root.is_symlink(), 'use a fresh directory')
    for path in (maya, llama, HERE.parent):
        require(not root.resolve().is_relative_to(path.resolve()), 'choose a directory outside the checkouts')
    root.mkdir(mode=0o700)
    root = root.resolve()
    export(root, maya, llama)
    overlay(root, TRIALS[name])
    spec = plan(root, name)
    check_plan(root, spec)
    with (root / 'plan.json').open('x') as out:
        out.write(encoded(spec))
    return verify(root)


def build_id(spec, flavor):
    return spec['trial'] + '-' + flavor + '-' + hashlib.sha256(encoded(spec).encode()).hexdigest()[:12]


def cmake(root, folder, rocm, spec, flavor):
    build = spec['builds'][flavor]
    label = build_id(spec, flavor)
    # ggml assertions use __FILE__. Trim the checkout prefix in C as well as C++ and HIP.
    mapping = '-ffile-prefix-map=' + str(root) + '=.'
    options = dict(CMAKE_BUILD_TYPE='Release', CMAKE_SKIP_RPATH='ON', CMAKE_EXPORT_COMPILE_COMMANDS='ON',
                   MAYA_BUILD_ID=label, MAYA_PORTABLE='ON', MAYA_BUILD_TESTS='OFF', MAYA_ENABLE_HIP='ON',
                   MAYA_ENABLE_CUDA='OFF', MAYA_PREFILL_MMQ='ON', MAYA_NATIVE_EXPERTS='ON',
                   MAYA_GGML_DIR=root / 'llama.cpp', CMAKE_HIP_ARCHITECTURES='gfx906', Q4_HIP_ARCHITECTURES='gfx906',
                   CMAKE_HIP_PLATFORM='amd', CMAKE_HIP_COMPILER=rocm / 'llvm/bin/clang++',
                   CMAKE_HIP_COMPILER_ROCM_ROOT=rocm, CMAKE_PREFIX_PATH=rocm,
                   CMAKE_C_FLAGS=shlex.quote(mapping), CMAKE_CXX_FLAGS=shlex.join([mapping, *build['CXX']]),
                   CMAKE_HIP_FLAGS=shlex.join([mapping, '-std=c++20', '-fno-fast-math', *build['HIP']]),
                   FETCHCONTENT_FULLY_DISCONNECTED='ON')
    return ['cmake', '-S', root / 'maya', '-B', folder, '-G', 'Ninja',
            *(f'-D{k}={v}' for k, v in options.items())]


def audit_commands(commands, flags):
    seen = set()
    suffix = 0
    inspect_sampler = '-DDS4_TEST_POINT167=1' in flags['HIP']
    sampler = 0
    for record in commands:
        path = Path(record['file'])
        tokens = record.get('arguments') or shlex.split(record['command'])
        test = [x for x in tokens if x.startswith(('-DDS4_TEST_', '-UDS4_TEST_'))]
        if path.name == 'suffix_drafter.cpp' and any('CMakeFiles/maya_spec.dir/' in arg for arg in tokens):
            require(test == flags['CXX'], 'inconsistent suffix drafter flags')
            suffix += 1
        aux = (inspect_sampler and path.name == 'sampler.cu' and
               any('CMakeFiles/maya_kernels.dir/' in arg for arg in tokens))
        if not aux and not any('CMakeFiles/maya-ds4.dir/' in arg for arg in tokens):
            continue
        lang = 'HIP' if path.suffix == '.cu' else 'CXX'
        require(test == flags[lang], 'unexpected test flags on ' + path.name)
        require('-DMAYA_USE_HIP=1' in tokens and '-DMAYA_HIP_WAVE64=1' in tokens, 'missing HIP wave64 flags')
        # Host launchers use the C string as well as the device offload target.
        arch = [x for x in tokens if x.startswith(('-DMAYA_HIP_ARCHS', '-UMAYA_HIP_ARCHS'))]
        require(arch == ['-DMAYA_HIP_ARCHS="gfx906"'] and
                not any(x.startswith('MAYA_HIP_ARCHS') for x in tokens), 'unexpected HIP host target')
        require(aux or '-DMAYA_NATIVE_EXPERTS=1' in tokens, 'missing native expert support')
        if lang == 'HIP':
            standards = [arg for arg in tokens if arg.startswith('-std=')]
            require(standards and standards[-1] in ('-std=c++20', '-std=gnu++20'), 'HIP requires C++20')
            require([t for t in tokens if t.startswith('--offload-arch=')] == ['--offload-arch=gfx906'],
                    'unexpected HIP architecture')
            require('-fno-fast-math' in tokens and not {'-ffast-math', '-Ofast'} & set(tokens),
                    'unexpected floating point flags')
        if aux:
            sampler += 1
            continue
        require(path.name not in seen, 'duplicate compilation unit')
        seen.add(path.name)
    require(UNITS == seen and suffix == 1, 'unexpected maya-ds4 compilation units')
    require(sampler == int(inspect_sampler), 'missing or duplicated HIP sampler unit')


def build(root, rocm, jobs):
    spec = verify(root)
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'native Linux x86-64 builds only')
    require((rocm / 'llvm/bin/clang++').is_file(), 'missing ROCm clang++')
    folder = root / 'build'
    folder.mkdir(mode=0o700)
    env = build_env(folder)
    env.update(ROCM_PATH=str(rocm), GIT_CEILING_DIRECTORIES=str(root))
    outputs = {}
    for flavor, flags in spec['builds'].items():
        dest = folder / flavor
        sp.run(cmake(root, dest, rocm, spec, flavor), cwd=root, env=env, check=True)
        audit_commands(json.loads((dest / 'compile_commands.json').read_text()), flags)
        sp.run(['cmake', '--build', dest, '--target', 'maya-ds4', '--parallel', str(jobs)],
               env=env, cwd=root, check=True)
        binary = dest / 'maya-ds4'
        require(binary.is_file() and not binary.is_symlink() and os.access(binary, os.X_OK), 'missing executable')
        elf = sp.check_output(['readelf', '-W', '-h', '-S', '-d', binary], env=env, text=True)
        require(all(k in elf for k in ('ELF64', 'X86-64', '.hip_fatbin', 'libamdhip64')), 'unexpected ELF')
        require(os.fsencode(root) not in binary.read_bytes(), 'build path embedded in output')
        outputs[str(binary.relative_to(folder))] = digest(binary)
    verify(root)
    with (folder / 'SHA256SUMS').open('x') as out:
        for path, sha in outputs.items():
            out.write(f'{sha}  {path}\n')
    print('Built local candidates only. Hardware validation pending.')


def check(maya, llama):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        export(root, maya, llama)
        original = inventory(root / 'maya')
        for name, trial in TRIALS.items():
            overlay(root, trial)
            spec = plan(root, name)
            require(spec['sources']['maya'] != original, 'empty overlay')
            check_plan(root, spec)
            overlay(root, trial, True)
            require(inventory(root / 'maya') == original, name + ' did not reverse')
            print('PASS ', name, 'and exact reversal', flush=True)
        for file in reversed(BASE):
            patch(root, file, True)
        unpack(maya, PIN, root / 'unpatched', build_env(root))
        require(inventory(root / 'unpatched') == inventory(root / 'maya'), 'base reversal')
        print('PASS  all base changes reverse to pinned Maya')


def check_plan(root, spec):
    trial = TRIALS[spec['trial']]
    require(trial.switch in (HERE / trial.patch).read_text(), 'missing trial switch')
    a, b = [spec['arms'][arm] for arm in ('control', 'trial')]
    changed = {k for k in a['environment'] if a['environment'][k] != b['environment'][k]}
    require(changed == ({trial.switch} if trial.runtime else set()), 'runtime changes')
    require((a['build'] == b['build']) == trial.runtime, 'unexpected control build')
    for flavor, flags in spec['builds'].items():
        cmd = cmake(root, root / 'build' / flavor, Path('/opt/rocm'), spec, flavor)
        require('-DFETCHCONTENT_FULLY_DISCONNECTED=ON' in cmd, 'offline build')
        for lang in ('CXX', 'HIP'):
            actual = next(x for x in cmd if str(x).startswith('-DCMAKE_' + lang + '_FLAGS='))
            expected = [] if lang not in trial.language.split('+') or flavor == 'control' else ['-D' + trial.switch + '=1']
            if lang == 'HIP' and trial.shared_hip:
                expected = ['-D' + symbol + '=1' for symbol in trial.shared_hip] + expected
            if lang == 'CXX' and trial.shared_cxx:
                expected = ['-D' + symbol + '=1' for symbol in trial.shared_cxx] + expected
            require([v for v in shlex.split(actual.split('=', 1)[1]) if v.startswith('-D')] == expected == flags[lang],
                    'unexpected compiler definitions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--trial', choices=TRIALS)
    mode.add_argument('--verify', type=Path)
    mode.add_argument('--build', type=Path)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--rocm', type=Path, default=Path('/opt/rocm'))
    parser.add_argument('--jobs', type=int, default=2)
    opts = parser.parse_args()
    if bool(opts.trial) != bool(opts.out) or opts.jobs <= 0:
        parser.error('specify --out only with --trial and choose positive --jobs')
    if opts.trial or opts.check:
        if not opts.maya or not opts.llama:
            parser.error('--maya and --llama are required for --trial or --check')
        if opts.check:
            check(opts.maya, opts.llama)
        else:
            prepare(opts.out, opts.maya, opts.llama, opts.trial)
            print('Prepared', opts.trial, 'in', opts.out, 'with no build or execution')
    elif opts.build:
        build(opts.build.resolve(), opts.rocm.resolve(), opts.jobs)
    else:
        verify(opts.verify.resolve())
        print('PASS  source digests and complete plan')


if __name__ == '__main__':
    main()
