#!/usr/bin/env python3
"""Check all signed-nibble neighborhoods and both offline schedule tables."""
import unittest
import maya_read286 as reader


class ReadTests(unittest.TestCase):
    def test_signed_nibbles(self):
        # The low nibble may inherit four bits from the byte on its left.
        # The final OR with one must discard the only surviving one.
        for pair in range(65536):
            for shift in (4, 8):
                byte = (pair >> shift) & 255
                signed = byte - 256 if byte >= 128 else byte
                word = byte * 257 - (65536 if byte >= 128 else 0)
                nibble = byte >> 4
                expected = 2 * (nibble - 16 if nibble >= 8 else nibble) + 1
                self.assertEqual((signed >> 3) | 1, expected)
                self.assertEqual((word >> 11) | 1, expected)

    def test_compilers(self):
        pairs = reader.results()
        self.assertEqual(set(reader.ACTIVE), {'trit282','tile238','line247'})
        for layout, before, after in [('trit282',738,671), ('pack239',687,682),
                                      ('line247',678,627), ('tile238',526,456)]:
            control, trial, old, new = pairs[layout,'fused']
            self.assertEqual((int(control['noalias20']),int(trial['noalias20'])), (before,after))
            self.assertEqual(trial['stores'],'0')
            self.assertEqual(trial['ordered20'], trial['noalias20'])
            self.assertEqual(trial['ordered9'], trial['noalias9'])
            self.assertEqual(control['object_sha256'],pairs[layout,'separate'][0]['object_sha256'])
            self.assertEqual(trial['object_sha256'],pairs[layout,'separate'][1]['object_sha256'])
            if layout == 'trit282':
                self.assertEqual((int(control['stores']),int(trial['stores'])), (1,0))
                self.assertEqual((float(old['cycles_per_block_20']),float(new['cycles_per_block_20'])),
                                 (34.20,36.20))
        # The 62-byte separate case regresses. The 70-byte path also has
        # a small ordered 9-block regression with separate rounding.
        for name, field in [('pack239','noalias20'),('tile238','ordered9')]:
            control, trial, _, _ = pairs[name,'separate']
            self.assertGreater(int(trial[field]),int(control[field]))


if __name__ == '__main__':
    unittest.main()
