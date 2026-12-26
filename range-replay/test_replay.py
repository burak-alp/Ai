import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from fixture import rows
from replay import Monitor, Sample, read_log, replay


class RangeTests(unittest.TestCase):
    def test_warmup(self):
        m = Monitor()
        self.assertEqual([m.step(Sample(i / 20, 2, 2)).state for i in range(3)],
                         ["recovering", "recovering", "paired"])

    def test_one_sensor_is_temporary(self):
        m = Monitor(min_pairs=1)
        m.step(Sample(0, 1, 1))
        for t in [.1, .2, .25]:
            self.assertEqual(m.step(Sample(t, None, 1)).state, "single")
        self.assertIsNone(m.step(Sample(.3, None, 1)).estimate_m)

    def test_no_arbitrary_winner(self):
        m = Monitor(min_pairs=1)
        m.step(Sample(0, 1, 1))
        self.assertIsNone(m.step(Sample(.05, 1, 2)).estimate_m)
        self.assertIsNone(m.step(Sample(.1, 1, None)).estimate_m)

    def test_no_carry_forward(self):
        m = Monitor(min_pairs=1)
        m.step(Sample(0, 1, 1))
        self.assertIsNone(m.step(Sample(.05, None, None)).estimate_m)
        self.assertIsNone(m.step(Sample(.1, 1, None)).estimate_m)

    def test_timestamp_jump(self):
        m = Monitor(min_pairs=2)
        m.step(Sample(0, 1, 1))
        self.assertEqual(m.step(Sample(10, 1, 1)).state, "recovering")

    def test_bad_values(self):
        m = Monitor()
        self.assertEqual(m.step(Sample(0, float("nan"), math.inf)).state, "unknown")
        for t in [0, -1, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                m.step(Sample(t, 1, 1))

    def test_ground_truth_is_optional(self):
        _, report = replay([Sample(i / 20, 1, 1) for i in range(10)])
        self.assertIsNone(report["mae_mm"])

    def test_fault_injection(self):
        trace, report = replay(Sample(*r[:4]) for r in rows())
        self.assertEqual(len(trace), 240)
        for index in [*range(88, 102), *range(145, 157)]:
            self.assertIsNone(trace[index].estimate_m)
        self.assertEqual(trace[157].state, "recovering")
        self.assertEqual(trace[159].state, "paired")
        self.assertGreater(report["coverage_pct"], 70)

    def test_no_label_leakage(self):
        a, _ = replay(Sample(*r[:4]) for r in rows())
        b, _ = replay(Sample(*r[:3]) for r in rows())
        self.assertEqual(a, b)

    def test_malformed_csv(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            for content in ["a,b,c\n", "time_s,radar_m,tof_m\n0,no,1", "time_s,radar_m,tof_m\n0,1"]:
                p.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(read_log(p))


if __name__ == "__main__":
    unittest.main()
