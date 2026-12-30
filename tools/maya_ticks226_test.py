#!/usr/bin/env python3
"""Synthetic clock readings. These numbers are not device benchmarks."""
import csv
import io
import sys
import unittest

sys.dont_write_bytecode = True
from maya_sample150 import OFFSETS
from maya_ticks226 import check_clock_sites, parse, report


def session(widths=(1, 4), khz=25000):
    lines = []
    for group, width in enumerate(widths):
        extra = []
        for j, offset in enumerate(OFFSETS):
            window, layer = 8*group + 1, (offset + group) % 40
            count = 0 if j == 0 else 1
            byte_count = count * (6912000 if layer < 20 else 7649280)
            row = ['sample150g', window, layer, width, 1 if width == 1 else 2, count, byte_count, 1, 1]
            times = [1, 2, 0, 4, 5, 6, 0.02*(j+1), 8, 9]
            lines.append(' '.join(map(str, row)) + ' ' + ' '.join(f'{v:.6f}' for v in times))
            extra.append(f'ticks226 {window} {layer} {khz} {100*j+200} {count*300}')
        lines.extend(extra)
    return lines + [f'sample150_end {len(widths)*8}']


def table(lines, mode):
    stream = io.StringIO()
    report(parse(lines), mode, stream)
    return list(csv.DictReader(stream.getvalue().splitlines()))


class Clock(unittest.TestCase):
    def test_instruction_positions(self):
        body = ''.join('s_memrealtime s[8:9]\nflat_load_dword v3, v[1:2] ' + offset + 'glc\n'
                       's_waitcnt vmcnt(0) lgkmcnt(0)\ns_cbranch_execnz .loop\ns_memrealtime s[6:7]\n'
                       for offset in ('', 'offset:144 ', 'offset:148 ', 'offset:152 '))
        check_clock_sites(body)
        for token in ('s_waitcnt', 's_memrealtime', 'flat_load_dword', 's_cbranch_execnz', 'offset:144', 'glc'):
            with self.assertRaises(ValueError):
                check_clock_sites(body.replace(token, 'gone', 1))

    def test_scales_and_means(self):
        for khz in (25000, 100000):
            lines = session(khz=khz)
            lines.insert(1, 'irrelevant engine chatter')
            per_layer = table(lines, 'layer')
            self.assertEqual(len(per_layer), 6)
            self.assertEqual([r['layer'] for r in per_layer], ['0', '13', '27', '1', '14', '28'])
            by_width = table(lines, 'width')
            self.assertEqual([(r['path'], r['width'], r['pulls_per_visit'], r['visits']) for r in by_width],
                             [('1', '1', '0', '1'), ('1', '1', '1', '2'),
                              ('2', '4', '0', '1'), ('2', '4', '1', '2')])
            for r in by_width:
                pulls = int(r['pulls_per_visit'])
                self.assertEqual(int(r['total_bytes']), pulls * (6912000 + 7649280))
                front = (200 + 150*pulls)*1000/khz
                flags = 300*pulls*1000/khz
                self.assertEqual([float(r[k]) for k in ('fetch_us', 'publish_poll_us', 'ready_poll_us',
                                                        'remainder_us', 'cpu_wait_us')],
                                 [4000, front, flags, 4000-front-flags, 20+30*pulls])

    def test_wrap_and_total(self):
        lines = session([16]*41)
        self.assertEqual(len(parse(lines)), 123)
        self.assertEqual(sum(int(r['visits']) for r in table(lines, 'layer')), 123)
        lines = session([1])
        lines[3] = 'ticks226 1 0 25000 100000 0'
        self.assertEqual(table(lines, 'width')[0]['remainder_us'], '0.000000')

    def test_invalid(self):
        good = session()
        for i in range(len(good)):
            with self.assertRaises(ValueError):
                parse(good[:i]+good[i+1:])
        for line in ['sample150 0', 'ticks226 1 0', 'ticks226 1 0 0 1 0', 'ticks226 1 0 25000 0 0',
                     'ticks226 1 0 25000 4294967295 0', 'ticks226 1 0 25000 200 1',
                     'ticks226 1 0 25000 100001 0', 'ticks226 1 1 25000 200 0',
                     'ticks226 2 0 25000 200 0', 'ticks226 1 0 25001 200 0',
                     'ticks226 1 0 25000 -1 0', 'ticks226 1 0 25000 nan 0']:
            with self.assertRaises(ValueError, msg=line):
                parse(good[:3]+[line]+good[4:])
        for bad in [good*2, good+good[3:4], good[:4]+['ticks226 1 13 25000 200 0']+good[5:],
                    good[:3]+good[4:6]+good[3:4]+good[6:], [line.replace(' 6912000 ', ' 32 ') for line in good]]:
            with self.assertRaises(ValueError):
                parse(bad)


if __name__ == '__main__':
    unittest.main()
