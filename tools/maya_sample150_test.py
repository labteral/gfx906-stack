#!/usr/bin/env python3
"""Exercise CPU group accounting and legacy capture parsing without a GPU."""
import csv
import io
import unittest

from maya_sample150 import OFFSETS, parse, report
from maya_ready169 import check, read, read_public


def fixture(widths=(1, 3, 5), *, legacy=False, zero=False):
    lines = []
    for i, width in enumerate(widths):
        experts = (0, 3, 6 if width == 1 else 7)
        for j, offset in enumerate(OFFSETS):
            groups = experts[j]
            n = groups * (2 if width > 1 else 1)
            fields = ["sample150" if legacy else "sample150g", 1+8*i, (offset+i) % 40,
                      width, 1 if width == 1 else 2, 0, 0, n]
            if not legacy:
                fields.append(groups)
            ms = (1, 2, 0, 4, 5, 6, 0 if zero else (0, 1, 3)[j]*(i+1), 8, 9)
            lines.append(" ".join(map(str, fields)) + " " + " ".join(f"{v:.6f}" for v in ms))
    return lines + [f"sample150_end {8*len(widths)}"]


def table(lines, mode):
    output = io.StringIO()
    report(parse(lines), mode, output)
    return list(csv.DictReader(output.getvalue().splitlines()))


class Groups(unittest.TestCase):
    def test_population(self):
        rows = read()
        check(rows)
        counts = [r for r in read_public() if r["scope"] == "held" and
                  r["policy"] == "rank131" and r["lane"] == "cpu"]
        self.assertTrue(counts and all(r["groups"] == r["passes8"] for r in counts))
        self.assertEqual([sum(r[k] for r in rows) for k in ("layer_windows", "entries", "picks", "seven_plus")],
                         [72600, 412649, 420595, 21597])

    def test_separate_paths_and_widths(self):
        grouped = table(fixture(), "cpu")
        self.assertEqual([r["distinct_cpu"] for r in grouped], ["0", "1-3", "4-6", "0", "1-3", "7+"])
        self.assertEqual([r["wait_share_pct"] for r in grouped], ["0.000000", "25.000000", "75.000000"]*2)
        r = grouped[-1]
        self.assertEqual([r[k] for k in ("cpu_groups", "cpu_picks", "wait_ms", "median_wait_us", "p95_wait_us")],
                         ["14", "28", "15.000000", "7500.000000", "9000.000000"])
        detailed = table(fixture(), "width-cpu")
        self.assertEqual([r["width"] for r in detailed], ["1"]*3+["3"]*3+["5"]*3)
        self.assertEqual([r["wait_share_pct"] for r in detailed], ["0.000000", "25.000000", "75.000000"]*3)

    def test_boundaries(self):
        lines = fixture((16,), zero=True)
        for cpu, groups in ((96, 6), (96, 96), (0, 0)):
            fields = lines[0].split()
            fields[7:9] = [str(cpu), str(groups)]
            rows = table([" ".join(fields)] + lines[1:], "cpu")
            self.assertTrue(all(r["wait_share_pct"] == "" for r in rows))
        for cpu, groups in ((97, 7), (96, 5), (1, 0), (0, 1), (12, 13), (1, -1), (0, 256)):
            fields = lines[0].split()
            fields[7:9] = [str(cpu), str(groups)]
            with self.assertRaises(ValueError):
                parse([" ".join(fields)] + lines[1:])

    def test_legacy_and_mixed(self):
        old = fixture(legacy=True)
        self.assertEqual(table(old, "layer-width"), table(fixture(), "layer-width"))
        with self.assertRaises(ValueError):
            table(old, "cpu")
        with self.assertRaises(ValueError):
            parse(old[:2] + fixture()[2:])


if __name__ == "__main__":
    unittest.main()
