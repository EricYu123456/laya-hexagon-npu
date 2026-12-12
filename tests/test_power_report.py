"""Replay five short-input Pi runs with matched pause and resident settings."""
from pathlib import Path
import unittest

from audit_pinned import audit, read_report
from benchmark_latency import load_pinned_settings, load_plan


REPORTS = Path(__file__).resolve().parents[1] / "reports"
REFERENCE = REPORTS / "pinned-2026-12-12/six-mixed-v4.json.gz"


class PowerEvidenceTests(unittest.TestCase):
    def test_output_and_graph_identity_across_modes(self):
        cases = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", ["alarm", "refund", "card-route"])
        records = read_report(REFERENCE)["measurements"]["npu"]["records"]
        harnesses = set()
        for mode, delay in [(0, 1), (1, 1), (1, 0), (0, 0), (1, 10)]:
            with self.subTest(mode=mode, delay=delay):
                path = REPORTS / f"power-2026-12-12/power-{mode}-{delay}.json.gz"
                data = read_report(path)
                harnesses.add(data["harness_sha256"]["benchmark_latency.py"])
                expected = load_pinned_settings(REFERENCE)
                if mode:
                    expected["sustained"] = True
                rows = audit(data, cases, expected)
                self.assertEqual([row["id"] for row in rows if row["passes_every_question_and_speed"]], ["refund"])
                self.assertFalse(any(row["questions_outside_one_percent"] for row in rows))
                self.assertEqual((data["pattern"], data["repeats"], data["idle_seconds"]), ("alternating", 5, delay))
                npu = data["measurements"]["npu"]
                self.assertEqual(npu["cpu_affinity"], [4, 5, 6, 7])
                self.assertEqual(npu["counters"]["npu_calls"], 24)
                for key, record in npu["records"].items():
                    self.assertEqual(record["result"], records[key]["result"])
                    self.assertEqual(record["tokens"], records[key]["tokens"])
        self.assertEqual(len(harnesses), 1)
