#!/usr/bin/env python3
"""Exercise the host reader on synthetic procfs counters, without a model."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from host_pressure318 import pool_size, process_counters, report, snapshot


class HostPressure(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        pressure = self.root / "pressure"
        pressure.mkdir()
        self.samples = []
        for i, user in enumerate((0, 10, 90, 100)):
            # Active = user + nice + system + irq + softirq. Include huge guest fields.
            (self.root / "stat").write_text(
                f"cpu  {user} {i} {2*i} {90*i-user} {2*i} {i} {i} {3*i} {900*i} {500*i}\n"
                "cpu0 0\ncpu2 0\nbtime 1700000000\n")
            (pressure / "cpu").write_text(f"some avg10=9.51 total={i*i*100}\nfull total=0\n")
            (pressure / "memory").write_text(f"some total={i*10}\nfull total={i*3}\n")
            t = i * 1_000_000_000
            with patch("time.monotonic_ns", side_effect=[t, t + 4_000]):
                self.samples.append(snapshot(self.root))

    def test_intervals(self):
        result = report(self.samples, "A1", 1, "passed", 0)
        self.assertEqual((result["scope"], result["decision"], result["online_cpus"]), ("serial", "review", 2))
        phases = result["phases"]
        self.assertEqual([p["busy_pct"] for p in phases.values()], [15, 85, 15])
        run = phases["during"]
        self.assertEqual((run["busy_cpus"], run["iowait_pct"], run["steal_pct"]), (1.7, 2, 3))
        self.assertEqual((run["wall_us"], run["read_error_us"]), (1_000_000, 4))
        self.assertIsNone(run["engine_cpu_s"])
        self.assertIsNone(run["engine_cpus"])
        self.assertEqual(run["stalls_us"], {"cpu_some": 300, "memory_some": 10, "memory_full": 3,
                                           "io_some": None, "io_full": None})
        for key in ("boot_s", "begin_ns", "end_ns", "ticks", "1700000000"):
            self.assertNotIn(key, json.dumps(result))

    def test_traffic_and_outcome(self):
        for state, other, expected in (("passed", None, "unknown"), ("unknown", 0, "unknown"),
                                       ("passed", 1, "exclude"), ("interrupted", 0, "exclude"),
                                       ("failed", None, "exclude"), ("passed", 0, "review")):
            result = report(self.samples, "Qwen4", 4, state, other)
            self.assertEqual((result["decision"], result["scope"]), (expected, "aggregate"))
        for n, other in ((0, 0), (1, -1)):
            with self.assertRaises(ValueError):
                report(self.samples, "B1", n, "passed", other)

    def test_engine_ticks(self):
        pid = 27371
        path = self.root / str(pid) / "stat"
        path.parent.mkdir()
        for i, (sample, user, system) in enumerate(zip(self.samples, [0, 40, 340, 380], [0, 10, 85, 95])):
            # comm need not be a valid text string. Inject large child counters.
            path.write_bytes(b"27371 (engine ) with\n \xff) S " + b"0 " * 10 +
                             f"{user} {system} {5000*i} {4000*i} 0 0 15 0 55123 0\n".encode())
            with patch("os.sysconf", return_value=250):
                sample["engine"] = snapshot(self.root, pid)["engine"]
        result = report(self.samples, "B1", 1, "passed", 0)
        run = result["phases"]["during"]
        self.assertEqual((run["engine_cpu_s"], run["engine_cpus"]), (1.5, 1.5))
        for private in ("pid", "27371", "55123", "hz"):
            self.assertNotIn(private, json.dumps(result))
        for key, value in (("pid", 999), ("start", 55124), ("hz", 100), ("hz", 0),
                           ("user", 25), ("system", 5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                samples = copy.deepcopy(self.samples)
                samples[2]["engine"][key] = value
                report(samples, "A1", 1)
        self.samples[2]["engine"] = None
        with self.assertRaises(ValueError):
            report(self.samples, "A1", 1)
        for invalid in (b"27371 (a) S 0 0", b"42 (a) S " + b"0 " * 20,
                        b"27371 (a) Z " + b"0 " * 20):
            path.write_bytes(invalid)
            with self.assertRaises(ValueError):
                process_counters(self.root, pid)

    def test_inconsistent_captures(self):
        for key, value in (("boot_s", 3), ("cpus", [0, 1]), ("cpus", [2, 2]),
                           ("begin_ns", 1), ("end_ns", 0), ("ticks", [0]*8),
                           ("ticks", [True]*8), ("ticks", self.samples[1]["ticks"]),
                           ("stalls_us", {}), ("ticks", [1, 2])):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                samples = copy.deepcopy(self.samples)
                samples[2][key] = value
                report(samples, "A1", 1)
        for key, value in (("cpu_some", 50), ("io_some", 0), ("memory_full", 50)):
            with self.subTest(stall=key), self.assertRaises(ValueError):
                samples = copy.deepcopy(self.samples)
                samples[2]["stalls_us"][key] = value
                report(samples, "B1", 1)
        self.samples[2]["ticks"][4] = 1  # Linux iowait can decrease independently.
        with self.assertRaises(ValueError):
            report(self.samples, "B1", 1)

    def test_pool_participants(self):
        maya = "ds4: 400 routed experts on the CPU lane (2.5 GB"
        copied = maya + "): 300 copied into RAM (1 NUMA parts), the rest in place in the model's files; 15 threads"
        mapped = maya + ", in place in the model's files), 12 threads"
        ram = maya + " of RAM, 1 NUMA parts), 12 threads"
        qwen = "strata generate: 14 expert-pool workers + the host thread"
        self.assertEqual(pool_size([copied], "A1", 15), 15)
        self.assertEqual(pool_size([mapped], "A1", 12), 12)
        self.assertEqual(pool_size([ram], "B1", 12), 12)
        self.assertEqual(pool_size([qwen], "Qwen4", 15), 15)
        for task, count, lines in (
                ("A1", 15, [copied, copied]), ("B1", 12, [copied]), ("Qwen4", 14, [qwen]),
                ("Qwen4", 15, [qwen.split(" +")[0]]), ("Qwen4", 15, [qwen+" (UNUSED: --no-pool)"]),
                ("A1", 15, [qwen]), ("Qwen4", 15, [copied]), ("A1", 15, []),
                ("A1", 12, [ram.replace("1 NUMA", "2 NUMA")]),
                ("B1", 12, [mapped, "ds4: CPU lane: cores, 12 threads (measured, ...)"])):
            with self.subTest(task=task, count=count), self.assertRaises(ValueError):
                pool_size(lines, task, count)

    def test_scheduler(self):
        root = self.root / "22171"
        tasks = root / "task"
        for t in (22171, 22172, 22173):
            (tasks / str(t)).mkdir(parents=True)

        def stat(t, policy, threads=3):
            data = [0] * 39
            data[0], data[17], data[19], data[38] = "S", threads, t * 10, policy
            return f"{t} (thread ) name) " + " ".join(map(str, data))

        for t, policy in ((22171, 0), (22172, 5), (22173, 5)):
            (tasks / str(t) / "stat").write_text(stat(t, policy))
        (root / "stat").write_text(stat(22171, 0))
        for sample in self.samples:
            sample["engine"] = snapshot(self.root, 22171, scheduler=True)["engine"]
        result = report(self.samples, "A1", 1, "passed", 0)
        self.assertEqual(result["policies"], {"OTHER": 1, "IDLE": 2})
        self.assertNotIn("2217", json.dumps(result))
        for counts in ({"OTHER": 3}, {"OTHER": 1, "IDLE": -1}, {}, {"wrong": 3}):
            samples = copy.deepcopy(self.samples)
            samples[2]["engine"]["policies"] = counts
            with self.assertRaises(ValueError):
                report(samples, "A1", 1)
        with self.assertRaises(ValueError):
            snapshot(self.root, scheduler=True)
        (root / "stat").write_text(stat(22171, 0, threads=4))
        with self.assertRaises(ValueError):
            snapshot(self.root, 22171, scheduler=True)
        (root / "stat").write_text(stat(22171, 0))
        (tasks / "22173" / "stat").write_text(stat(22173, 999))
        with self.assertRaises(ValueError):
            snapshot(self.root, 22171, scheduler=True)

    def test_missing_and_malformed_psi(self):
        pressure = self.root / "pressure"
        (pressure / "memory").write_text("some total=100\n")
        self.assertIsNone(snapshot(self.root)["stalls_us"]["memory_full"])
        for bad in ("", "some avg10=0\n", "some total=1\nsome total=2\n", "some total=-4\n"):
            (pressure / "cpu").write_text(bad)
            with self.assertRaises(ValueError):
                snapshot(self.root)
        (pressure / "cpu").unlink()
        (pressure / "memory").unlink()
        self.assertTrue(all(x is None for x in snapshot(self.root)["stalls_us"].values()))

    def test_cli(self):
        files = []
        for i, sample in enumerate(self.samples):
            path = self.root / f"{i}.json"
            path.write_text(json.dumps(sample))
            files.append(str(path))
        cli = [sys.executable, "-B", str(Path(__file__).with_name("host_pressure318.py")), "report",
               *files, "--task", "B1", "--sessions", "1", "--outcome", "passed"]
        summary = self.root / "startup.log"
        summary.write_text("ds4: 100 routed experts on the CPU lane (2.5 GB of RAM, 1 NUMA parts), 12 threads\n")
        verify = [*cli, "--other-requests", "0", "--pool-log", str(summary)]
        for options, code in (([], 2), (["--expect-total", "15"], 2), (["--expect-total", "12"], 0)):
            result = subprocess.run(verify + options, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            if not code:
                self.assertEqual(json.loads(result.stdout)["pool_participants"], 12)
        for args, code in (([], 1), (["--other-requests", "1"], 1), (["--other-requests", "0"], 0),
                           (["--other-requests", "-1"], 2)):
            result = subprocess.run(cli + args, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            if code != 2:
                self.assertEqual(json.loads(result.stdout)["task"], "B1")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_linux_reader(self):
        sample = snapshot(pid=os.getpid(), scheduler=True)
        self.assertTrue(sample["cpus"])
        self.assertEqual(sample["engine"]["pid"], os.getpid())
        self.assertTrue(sample["engine"]["policies"])


if __name__ == "__main__":
    unittest.main()
