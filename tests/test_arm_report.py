"""Check the same-board Arm decision layer measurements without QNN."""
import json
from pathlib import Path
import unittest

from audit_pinned import audit, read_report
from benchmark_fidelity import sha256_file
from benchmark_latency import load_pinned_settings, load_plan


REPORTS = Path(__file__).resolve().parents[1] / "reports"
ARM = REPORTS / "arm-2026-12-12"
BASE = ARM / "seven-arm-0.json.gz"
ACCEL = ARM / "seven-arm-1.json.gz"


class ArmReportTests(unittest.TestCase):
    def test_matched_graphs_and_outputs_against_native(self):
        config = load_pinned_settings(BASE)
        candidate = load_pinned_settings(ACCEL)
        self.assertNotIn("arm_head_sha256", config)
        self.assertEqual(candidate, {**config, "arm_head_sha256":
                                     "f86d5e06a453fe62648e1b956ad8c76775eb4775b6bf6bfb4607472114c725ae"})
        cases = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", ["alarm", "refund", "card-route"])
        short = load_plan(REPORTS / "evaluation-plans/pi-latency-short.json", [])
        timings = []
        for path, plan, delay, expected, passing in [
            (BASE, cases, 1, config, 1),
            (ACCEL, cases, 1, candidate, 1),
            (ARM / "seven-tiny-v7.json.gz", short, 0, candidate, 4),
        ]:
            with self.subTest(path=path):
                data = read_report(path)
                rows = audit(data, plan, expected)
                self.assertFalse(any(row["questions_outside_one_percent"] for row in rows))
                self.assertEqual(sum(row["passes_every_question_and_speed"] for row in rows), passing)
                self.assertEqual((data["pattern"], data["repeats"], data["idle_seconds"]), ("alternating", 5, delay))
                self.assertEqual(data["backend_order"], ["npu", "cpu"])
                npu = data["measurements"]["npu"]
                self.assertEqual(npu["cpu_affinity"], [4, 5, 6, 7])
                self.assertEqual(npu["counters"]["npu_calls"], 24)
                if delay:
                    timings.append([row["npu_median_ms"] for row in rows])
        before, after = timings
        self.assertTrue(all(a < b for b, a in zip(before, after, strict=True)))

    def test_receipts(self):
        settings = load_pinned_settings(ACCEL)
        groups = [ARM / "short-pinned-v7", REPORTS / "transitions-2026-12-12/shared-long-v3"]
        for folder, group in zip(groups, settings["shared_contexts"], strict=True):
            self.assertEqual(sha256_file(folder / "build.json"), group["build_sha256"])
            receipt = folder / "verification.json"
            self.assertEqual(sha256_file(receipt), group["verification_sha256"])
            probes = json.loads(receipt.read_text(encoding="utf-8"))["probes"]
            self.assertEqual(set(probes), set(map(str, group["buckets"])))
