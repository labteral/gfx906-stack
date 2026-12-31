#!/usr/bin/env python3
"""Exercise offline trial plans, command audits and refusal to overwrite inputs."""
import copy
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_prepare as p


def database(flags):
    out = []
    for name in sorted(p.UNITS):
        hip = name.endswith('.cu')
        arch = ['--offload-arch=gfx906', '-std=c++20', '-fno-fast-math'] if hip else []
        args = ['clang++', '-DMAYA_USE_HIP=1', '-DMAYA_HIP_WAVE64=1', '-DMAYA_NATIVE_EXPERTS=1',
                '-DMAYA_HIP_ARCHS="gfx906"', *flags['HIP' if hip else 'CXX'], *arch,
                '-o', 'CMakeFiles/maya-ds4.dir/' + name + '.o', name]
        out.append(dict(file=name, command=shlex.join(args)))
    if '-DDS4_TEST_POINT167=1' in flags['HIP']:
        out.append(dict(file='sampler.cu', arguments=['clang++', '-DMAYA_USE_HIP=1', '-DMAYA_HIP_WAVE64=1',
                        '-DMAYA_HIP_ARCHS="gfx906"', *flags['HIP'], '--offload-arch=gfx906', '-std=c++20',
                        '-fno-fast-math', '-o', 'CMakeFiles/maya_kernels.dir/sampler.cu.o', 'sampler.cu']))
    out.append(dict(file='suffix_drafter.cpp', arguments=['c++', *flags['CXX'],
                                                         '-o', 'CMakeFiles/maya_spec.dir/suffix_drafter.cpp.o']))
    return out


class TrialTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for file in ('maya/CMakeLists.txt', 'llama.cpp/ggml/CMakeLists.txt'):
            path = self.root / file
            path.parent.mkdir(parents=True)
            path.write_text('fixture\n')

    def test_matrix(self):
        for label in p.TRIALS:
            with self.subTest(label=label):
                spec = p.plan(self.root, label)
                if label == 'quant311':
                    self.assertEqual(spec['builds'], {'shared': {'CXX': ['-DDS4_TEST_QUANT311=1'], 'HIP': []}})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        self.assertEqual(spec['arms'][arm], dict(build='shared',
                            environment=dict(p.COMMON, DS4_TEST_QUANT311=value)))
                if label == 'bands313':
                    self.assertEqual(spec['builds'], {'shared': {'CXX': [], 'HIP': []}})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        self.assertEqual(spec['arms'][arm], dict(build='shared',
                            environment=dict(p.COMMON, DS4_CPU_FLOW='1', DS4_TEST_BANDS313=value,
                                             DS4_TEST_BANDS313_AUDIT='0')))
                p.check_plan(self.root, spec)
                self.assertEqual(spec['order'], ['control', 'trial', 'control'])
                for arm in ('control','trial'):
                    settings = spec['arms'][arm]['environment']
                    reader = label in p.COPY_TRIALS or label in p.AUTO265 or label in (
                        'iq1','pair248','stage251','share253','index259','signs263','iq2v263')
                    self.assertEqual(settings.get('DS4_IQ1S_ROWS'), '1' if reader else None)
                files = {'DS4_TEST_RANK131': 11827200}
                if label in p.COPY_TRIALS:
                    files['DS4_TEST_PLANES233_FILE'] = 15368
                    self.assertIn('maya_planes232.hpp' if label=='planes233' else 'maya_tile236.hpp',spec['inputs'])
                    self.assertEqual('maya_trit281.hpp' in spec['inputs'],label in ('trit282','trit286'))
                    self.assertIn('maya-planes233.patch',spec['inputs'])
                    if label!='planes233':
                        self.assertIn('maya-tile238.patch',spec['inputs'])
                    flags = {k:['-DDS4_TEST_PLANES233=1'] for k in ('CXX','HIP')}
                    if label in p.BUILD_LAYOUTS:
                        self.assertIn('maya-build242.patch',spec['inputs'])
                        flags['CXX'].append('-DDS4_TEST_BUILD242=1')
                    if label=='cap304':
                        flags['CXX'].extend(['-DDS4_TEST_READ286=1','-DDS4_TEST_DUO290=1'])
                        flags['HIP'].append('-DDS4_TEST_CAP304=1')
                        self.assertIn('maya_cap304.hpp',spec['inputs'])
                        self.assertIn('maya-duo290.patch',spec['inputs'])
                    if label in p.READER_CONTROLS:
                        self.assertIn('maya-read286.patch',spec['inputs'])
                        self.assertIn(p.COPY_TRIALS[p.COPY_BASES[label]].patch,spec['inputs'])
                        switch = 'DS4_TEST_READ286'
                        if label == 'duo290':
                            self.assertIn('maya-duo290.patch',spec['inputs'])
                            flags['CXX'].append('-DDS4_TEST_READ286=1')
                            switch = 'DS4_TEST_DUO290'
                        self.assertEqual(spec['builds']['control'],flags)
                        self.assertEqual(spec['builds']['trial'],dict(flags,CXX=flags['CXX']+['-D'+switch+'=1']))
                    else:
                        self.assertEqual(spec['builds']['shared'],flags)
                    for arm, value in (('control','0'),('trial','1')):
                        settings = spec['arms'][arm]['environment']
                        if label in p.BUILD_LAYOUTS:
                            self.assertEqual(settings['DS4_TEST_BUILD242'],value)
                            self.assertEqual(settings['DS4_TEST_PLANES233'],'1')
                        elif label=='cap304':
                            self.assertEqual(settings['DS4_TEST_CAP304'],value)
                            self.assertEqual(settings['DS4_TEST_PLANES233'],'1')
                        elif label in p.READER_CONTROLS:
                            self.assertEqual(settings['DS4_TEST_PLANES233'],'1')
                            self.assertNotIn('DS4_TEST_READ286',settings)
                            self.assertNotIn('DS4_TEST_DUO290',settings)
                        else:
                            self.assertEqual(settings['DS4_TEST_PLANES233'],value)
                        self.assertEqual(settings['DS4_FAST_IQ1S'],'0')
                self.assertEqual(spec['required_local_file'], files)
                if label in ('pair248','stage251','share253','index259'):
                    self.assertIn('maya_pair248.hpp',spec['inputs'])
                    self.assertNotIn('maya-planes233.patch',spec['inputs'])
                    flags={k:['-DDS4_TEST_PAIR248=1'] for k in ('CXX','HIP')}
                    if label in ('stage251','share253','index259'):
                        flags['CXX'].append('-DDS4_TEST_INDEX259=1' if label=='index259' else '-DDS4_TEST_STAGE251=1')
                        self.assertIn('maya-stage251.patch',spec['inputs'])
                    self.assertEqual(spec['builds']['shared'],flags)
                    for arm,value in (('control','0'),('trial','1')):
                        settings=spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_'+label.upper()],value)
                        if label=='share253':
                            self.assertEqual(settings['DS4_TEST_STAGE251'],'1')
                            self.assertIn('maya-share253.patch',spec['inputs'])
                        if label=='index259':
                            self.assertIn('maya-index259.patch',spec['inputs'])
                            self.assertNotIn('DS4_TEST_STAGE251',settings)
                            self.assertNotIn('DS4_TEST_SHARE253',settings)
                        other='STAGE251' if label=='pair248' else 'PAIR248'
                        self.assertNotIn('DS4_TEST_'+other,settings)
                        self.assertEqual(settings['DS4_FAST_IQ1S'],'0')
                        self.assertNotIn('DS4_TEST_PLANES233',settings)
                if label == 'even161':
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_EVEN161'], value)
                        self.assertEqual(settings['DS4_TEST_EVEN161_AUDIT'], '1')
                        self.assertNotIn('DS4_TEST_VOTE138', settings)
                layouts = {'row162': 'wo_b_row162', 'row165': 'wq_b_row165'}
                if label.startswith('scope158-') or label in layouts:
                    self.assertTrue({'maya-q6-140.patch', 'maya-scope158.patch'} <= spec['inputs'].keys())
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-DDS4_TEST_Q6140=1']})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_Q6140'], value)
                        role = layouts[label] if label in layouts else label.split('-')[1]
                        self.assertEqual(settings['DS4_TEST_Q6140_SCOPE'], role)
                    for mode in layouts:
                        self.assertEqual(f'maya-{mode}.patch' in spec['inputs'], label == mode)
                if label == 'q6140':
                    self.assertNotIn('maya-scope158.patch', spec['inputs'])
                    self.assertNotIn('DS4_TEST_Q6140_SCOPE', spec['arms']['trial']['environment'])
                if label == 'inline174':
                    self.assertEqual(spec['builds']['shared'], {'HIP': [], 'CXX': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_INLINE174'], value)
                        self.assertEqual(settings['DS4_TEST_INLINE174_AUDIT'], '0')
                        self.assertEqual(settings['DS4_STREAM_THREADS'], '1')
                        self.assertEqual(settings['DS4_STREAM_TOKEN_AB'], '0')
                if label == 'queue169':
                    self.assertEqual(spec['builds']['shared'], {'HIP': [], 'CXX': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_QUEUE169'], value)
                        self.assertEqual(settings['DS4_TEST_QUEUE169_AUDIT'], '0')
                        self.assertEqual(settings['DS4_CPU_FLOW'], '1')
                if label in ('bonus166', 'point167'):
                    switch = 'DS4_TEST_' + label.upper()
                    self.assertEqual(spec['builds']['shared'], {'HIP': ['-D' + switch + '=1'], 'CXX': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings[switch], value)
                        self.assertEqual(settings[switch + '_AUDIT'], '0')
                if label == 'width156':
                    self.assertEqual(spec['builds']['shared'], {'CXX': ['-DDS4_TEST_WIDTH156=1'], 'HIP': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_WIDTH156'], value)
                        self.assertEqual(settings['MAYA_DS4_DRAFT_COST'], '0')
                if label in ('pair179', 'sum204', 'pack206', 'mask208'):
                    symbol = 'DS4_TEST_' + label.upper()
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings[symbol], value)
                        self.assertEqual(settings[symbol+'_AUDIT'], '0')
                        if label in ('pair179', 'sum204'):
                            self.assertEqual(settings['DS4_CPU_FLOW'], '1')
                if label == 'rewrite186':
                    self.assertIn('maya_rewrite186.hpp', spec['inputs'])
                    self.assertIn('maya-anchor135.patch', spec['inputs'])
                    self.assertEqual(spec['builds']['shared'], {'CXX': ['-DDS4_TEST_REWRITE186=1'], 'HIP': []})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_REWRITE186'], value)
                        self.assertEqual(settings['DS4_TEST_REWRITE186_AUDIT'], '1')
                        self.assertEqual(settings['DS4_TEST_ANCHOR135'], '1')
                if label == 'next184':
                    self.assertIn('maya_next184.hpp', spec['inputs'])
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-DDS4_TEST_NEXT184=1']})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_NEXT184'], value)
                        self.assertEqual(settings['DS4_TEST_NEXT184_AUDIT'], '1')
                        self.assertEqual(settings['DS4_AHEAD'], '1')
                        self.assertEqual(settings['DS4_AHEAD_EXTRA'], '0')
                if label == 'dpp195':
                    self.assertIn('maya-route190.patch', spec['inputs'])
                if label == 'hot202':
                    self.assertIn('maya-shape200.patch', spec['inputs'])
                if label == 'wave222':
                    self.assertIn('maya-live152.patch', spec['inputs'])
                if label in p.AUTO265:
                    self.assertIn('maya-auto265.patch',spec['inputs'])
                    self.assertIn('maya_signs263.hpp',spec['inputs'])
                    self.assertEqual(spec['builds']['shared'],{'CXX':['-DDS4_TEST_AUTO265=1'],'HIP':[]})
                    for arm in ('control','trial'):
                        env = spec['arms'][arm]['environment']
                        self.assertEqual(env['DS4_TEST_AUDIT265'],'1')
                        for flag in ('DS4_IQ_OWN','DS4_IQ_AVX2','DS4_IQ_GATHER','DS4_IQ2V',
                                     'DS4_FAST_IQ2XXS','DS4_FAST_IQ1S','DS4_IQ1_PDEP'):
                            self.assertNotIn(flag,env)
                        for name in p.AUTO265:
                            self.assertEqual(env['DS4_TEST_'+name.upper()],str(int(name==label and arm=='trial')))
                if label in ('signs263','iq2v263'):
                    self.assertIn('maya-signs263.patch', spec['inputs'])
                    self.assertIn('maya_signs263.hpp', spec['inputs'])
                    self.assertEqual(spec['builds']['shared'], {'CXX': ['-DDS4_TEST_SIGNS263=1'], 'HIP': []})
                    for arm in ('control','trial'):
                        env = spec['arms'][arm]['environment']
                        self.assertEqual(env['DS4_IQ_OWN'], '1')
                        self.assertEqual(env['DS4_IQ_AVX2'], '1')
                        self.assertEqual(env['DS4_IQ_GATHER'], '0')
                        self.assertEqual(env['DS4_FAST_IQ2XXS'], '0')
                        for flag in ('signs263','iq2v263'):
                            self.assertEqual(env['DS4_TEST_'+flag.upper()], str(int(arm=='trial' and label==flag)))
                if label in ('group261', 'parallel261'):
                    self.assertIn('maya-group261.patch', spec['inputs'])
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-DDS4_TEST_GROUP261=1']})
                    for arm in ('control', 'trial'):
                        env = spec['arms'][arm]['environment']
                        self.assertEqual(env['DS4_TEST_GROUP261'], str(int(arm == 'trial' and label == 'group261')))
                        self.assertEqual(env['DS4_TEST_PAR261'], str(int(arm == 'trial' and label == 'parallel261')))
                if label in ('triple178', 'burst302'):
                    flags = ['-DDS4_TEST_FLAGS178=1', '-DDS4_TEST_TRIPLE141=1']
                    self.assertIn('maya-flags178.patch', spec['inputs'])
                    self.assertIn('maya-triple141.patch', spec['inputs'])
                    self.assertEqual('maya-burst302.patch' in spec['inputs'], label == 'burst302')
                    n = 1 if label == 'triple178' else 2
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': flags[:n]})
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': (flags + ['-DDS4_TEST_BURST302=1'])[:n+1]})
                    self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                if label in ('nap227', 'bank228'):
                    symbol = 'DS4_TEST_' + label.upper()
                    self.assertIn('maya-flags178.patch', spec['inputs'])
                    self.assertNotIn('maya-' + ('bank228' if label == 'nap227' else 'nap227') + '.patch', spec['inputs'])
                    common = ['-DDS4_TEST_FLAGS178=1']
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': common})
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': common + ['-D' + symbol + '=1']})
                    self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                    for switch in ('DS4_TEST_FLAGS178', symbol):
                        self.assertNotIn(switch, spec['arms']['trial']['environment'])
                if label in ('down293-8k', 'down293', 'code294', 'grid296'):
                    common = ['-DDS4_TEST_STOP272=1']
                    switch = '-DDS4_TEST_DOWN293_8K=1' if label.endswith('-8k') else '-DDS4_TEST_DOWN293=1'
                    if label in ('code294', 'grid296'):
                        common.append('-DDS4_TEST_DOWN293_8K=1')
                        switch = '-DDS4_TEST_CODE294=1'
                        self.assertIn('maya-code294.cuh', spec['inputs'])
                    if label == 'grid296':
                        common.append(switch)
                        switch = '-DDS4_TEST_GRID296=1'
                        self.assertIn('maya-code294.patch', spec['inputs'])
                        self.assertIn('maya-grid296.patch', spec['inputs'])
                        self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                    self.assertIn('maya-stop272.patch', spec['inputs'])
                    self.assertIn('maya-down293.patch', spec['inputs'])
                    self.assertNotIn('maya-perm255.patch', spec['inputs'])
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': common})
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': common + [switch]})
                if label in ('gate295', 'cap297'):
                    self.assertIn('maya-code294.cuh', spec['inputs'])
                    common = []
                    for name in ('perm255', 'step273', 'addr276', 'perm292'):
                        self.assertIn(f'maya-{name}.patch', spec['inputs'])
                        key = 'FILL292' if name == 'perm292' else name.upper()
                        common.append(f'-DDS4_TEST_{key}=1')
                    self.assertIn('maya-gate295.patch', spec['inputs'])
                    self.assertNotIn('maya-down293.patch', spec['inputs'])
                    switch = '-DDS4_TEST_GATE295=1'
                    if label == 'cap297':
                        common.append(switch)
                        switch = '-DDS4_TEST_CAP297=1'
                        self.assertIn('maya-cap297.patch', spec['inputs'])
                        self.assertNotIn('maya-grid296.patch', spec['inputs'])
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': common})
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': common + [switch]})
                    self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                if label in ('step273', 'perm273', 'addr276', 'perm276', 'perm292-fill', 'perm292'):
                    common = ['-DDS4_TEST_PERM255=1'] if label.startswith('perm') else []
                    addr = label in ('addr276', 'perm276', 'perm292-fill', 'perm292')
                    if addr:
                        common.append('-DDS4_TEST_STEP273=1')
                    switch = '-DDS4_TEST_ADDR276=1' if addr else '-DDS4_TEST_STEP273=1'
                    if label in ('perm292-fill', 'perm292'):
                        common.append(switch)
                        switch = '-DDS4_TEST_FILL292=1' if label.endswith('-fill') else '-DDS4_TEST_PERM292=1'
                    self.assertEqual('maya-perm292.patch' in spec['inputs'], label.startswith('perm292'))
                    self.assertIn('maya-step273.patch', spec['inputs'])
                    self.assertEqual('maya-perm255.patch' in spec['inputs'], label.startswith('perm'))
                    self.assertEqual('maya-addr276.patch' in spec['inputs'], addr)
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': common})
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': common + [switch]})
                    self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                if label in ('flags178', 'ring213', 'lifetime214', 'route190', 'finite191', 'dpp195',
                             'attn199', 'shape200', 'hot202', 'dual203', 'wave222', 'perm255', 'sign269', 'pick271', 'stop272',
                             'fold258', 'gate258', 'down258', 'light223', 'scratch224', 'limit225'):
                    symbol = 'DS4_TEST_' + label.upper()
                    self.assertEqual(spec['builds']['trial'], {'CXX': [], 'HIP': ['-D' + symbol + '=1']})
                    self.assertEqual(spec['builds']['control'], {'CXX': [], 'HIP': []})
                    self.assertEqual(spec['arms']['trial']['environment'], spec['arms']['control']['environment'])
                    self.assertNotIn(symbol, spec['arms']['trial']['environment'])
                if label == 'ack177':
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-DDS4_TEST_ACK177=1']})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings['DS4_TEST_ACK177'], value)
                        self.assertEqual(settings['DS4_TEST_ACK177_AUDIT'], '0')
                        self.assertEqual(settings['DS4_STREAM_TOKEN_AB'], '0')
                if label in ('split193', 'resident209'):
                    symbol = 'DS4_TEST_' + label.upper()
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-D'+symbol+'=1']})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        settings = spec['arms'][arm]['environment']
                        self.assertEqual(settings[symbol], value)
                        self.assertEqual(settings[symbol+'_AUDIT'], '0')
                        self.assertEqual(settings['DS4_STREAM_TOKEN_AB'], '0')
                if label == 'ticks226':
                    self.assertIn('maya-sample150.patch', spec['inputs'])
                if label == 'cost230':
                    self.assertIn('maya_cost230.hpp', spec['inputs'])
                    self.assertEqual(spec['builds']['shared'], {'CXX': [], 'HIP': ['-DDS4_TEST_COST230=1']})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        self.assertEqual(spec['arms'][arm]['environment']['DS4_TEST_COST230'], value)
                        self.assertEqual(spec['arms'][arm]['environment']['DS4_TEST_PLAN105'], '1')
                if label in ('sample150', 'ticks226'):
                    self.assertEqual(spec['builds']['shared'],
                                     {lang: ['-DDS4_TEST_SAMPLE150=1'] for lang in ('CXX', 'HIP')})
                    for arm, value in (('control', '0'), ('trial', '1')):
                        self.assertEqual(spec['arms'][arm]['environment']['DS4_TEST_SAMPLE150'], value)
                for flavor, flags in spec['builds'].items():
                    p.audit_commands(database(flags), flags)
                    folder = self.root / 'space in name'
                    cmd = p.cmake(folder, folder / flavor, Path('/opt/rocm'), spec, flavor)
                    for lang in ('C', 'CXX', 'HIP'):
                        arg = next(s for s in cmd if str(s).startswith('-DCMAKE_' + lang + '_FLAGS='))
                        self.assertIn('-ffile-prefix-map=' + str(folder) + '=.', shlex.split(arg.split('=', 1)[1]))
                    self.assertIn('-DCMAKE_HIP_ARCHITECTURES=gfx906', cmd)
                    self.assertIn('-DMAYA_PORTABLE=ON', cmd)
                    self.assertIn('-DMAYA_ENABLE_CUDA=OFF', cmd)
                if label in ('lane145', 'triple141', 'iq1', 'six149', 'live152', 'flags178', 'ring213', 'lifetime214',
                             'route190', 'finite191', 'dpp195', 'attn199', 'shape200', 'hot202', 'dual203', 'wave222',
                             'light223', 'scratch224', 'limit225', 'nap227', 'bank228', 'perm255', 'sign269', 'pick271', 'stop272',
                             'fold258', 'gate258', 'down258', 'step273', 'perm273', 'addr276', 'perm276',
                             'perm292-fill', 'perm292', 'gate295', 'cap297', 'down293-8k', 'down293', 'code294', 'grid296',
                             'tile286', 'line286', 'trit286', 'duo290', 'triple178', 'burst302'):
                    self.assertEqual(set(spec['builds']), {'control', 'trial'})
                else:
                    self.assertEqual(set(spec['builds']), {'shared'})
                for arm, env in spec['arms'].items():
                    self.assertEqual(env['environment']['DS4_TEST_ROUNDS142'], '1')
                    self.assertNotIn('DS4_TEST_RANK131', env['environment'])
                    for key, value in dict(MAYA_DS4_PIN_BY_NEED='1', DS4_STREAM_THREADS='1',
                                           DS4_STREAM_TOKEN_AB='0', DS4_LANE_CAL='none', DS4_LANE_CHECK='1',
                                           MAYA_DS4_DRAFT_COST='0', MAYA_DS4_FLOW_COPY_DMA='0').items():
                        self.assertEqual(env['environment'][key], value)

    def test_point_sampler_build(self):
        flags = {'HIP': ['-DDS4_TEST_POINT167=1'], 'CXX': []}
        original = database(flags)
        p.audit_commands(original, flags)
        for broken in (original[:-2] + original[-1:], original + [original[-2]]):
            self.assertRaises(ValueError, p.audit_commands, broken, flags)
        for old in (*flags['HIP'], '-DMAYA_HIP_WAVE64=1', '--offload-arch=gfx906', '-fno-fast-math'):
            broken = copy.deepcopy(original)
            broken[-2]['arguments'].remove(old)
            self.assertRaises(ValueError, p.audit_commands, broken, flags)
        for override in ('-Ofast', '-ffast-math', '-UDS4_TEST_POINT167'):
            broken = copy.deepcopy(original)
            broken[-2]['arguments'].append(override)
            self.assertRaises(ValueError, p.audit_commands, broken, flags)

    def test_incomplete_or_mixed_build(self):
        flags = {'HIP': [], 'CXX': ['-DDS4_TEST_ORIGIN147=1']}
        original = database(flags)
        p.audit_commands(original, flags)
        for broken in (original[1:], original[:-1], original + [original[0]]):
            self.assertRaises(ValueError, p.audit_commands, broken, flags)
        for old, new in (('-DMAYA_HIP_WAVE64=1', '-DMAYA_HIP_WAVE64=0'), ('gfx906', 'gfx1100'),
                         ('--offload-arch=gfx906', '--offload-arch=gfx1100'),
                         ('-DMAYA_HIP_ARCHS="gfx906"', '-DMAYA_HIP_ARCHS=gfx906'),
                         ('-DMAYA_HIP_ARCHS="gfx906"', ''),
                         ('-o ', '-UMAYA_HIP_ARCHS -o '), ('-o ', '-D MAYA_HIP_ARCHS=gfx1100 -o '),
                         ('-DMAYA_NATIVE_EXPERTS=1', ''), ('-fno-fast-math', '-ffast-math'),
                         ('-std=c++20', '-std=c++17'), ('-DDS4_TEST_ORIGIN147=1', ''),
                         ('-o ', '-DDS4_TEST_IQ1_SINGLE=1 -o ')):
            broken = copy.deepcopy(original)
            row = next(r for r in broken if old in r.get('command', ''))
            row['command'] = row['command'].replace(old, new)
            self.assertRaises(ValueError, p.audit_commands, broken, flags)
        original[-1]['arguments'].remove('-DDS4_TEST_ORIGIN147=1')
        self.assertRaises(ValueError, p.audit_commands, original, flags)

    def test_verify(self):
        plan = self.root / 'plan.json'
        spec = p.plan(self.root, 'vote138')
        self.assertIn(p.HEADER, spec['inputs'])
        plan.write_text(p.encoded(spec))
        self.assertEqual(p.verify(self.root), spec)
        modified = copy.deepcopy(spec)
        modified['arms']['control']['environment']['DS4_TEST_VOTE138'] = '1'
        plan.write_text(p.encoded(modified))
        self.assertRaises(ValueError, p.verify, self.root)
        plan.write_text(p.encoded(spec))
        link = self.root / 'maya/alias'
        link.symlink_to(plan)
        self.assertRaises(ValueError, p.verify, self.root)
        link.unlink()
        (self.root / 'maya/CMakeLists.txt').write_text('changed')
        self.assertRaises(ValueError, p.verify, self.root)

    def test_already_exists(self):
        maya, llama = self.root / 'maya', self.root / 'llama.cpp'
        self.assertRaises(FileExistsError, p.prepare, self.root, maya, llama, 'gate143')
        self.assertRaises(ValueError, p.prepare, maya / 'inside', maya, llama, 'gate143')
        self.assertFalse((maya / 'inside').exists())
        self.assertEqual((maya / 'CMakeLists.txt').read_text(), 'fixture\n')


if __name__ == '__main__':
    unittest.main()
