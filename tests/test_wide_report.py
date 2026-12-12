"""Replay the Pi measurements of a second graph set from the same CPU baseline."""
from pathlib import Path
import unittest

from audit_pinned import audit, read_report
from benchmark_fidelity import sha256_file
from benchmark_latency import load_pinned_settings, load_plan


REPORTS = Path(__file__).resolve().parents[1] / "reports"
WIDE = REPORTS / "wide-2026-12-12"
PAIR = WIDE / "p12-medium-only.json.gz"
PLAN = REPORTS / "evaluation-plans/pi-latency-all.json"


class WideReportTests(unittest.TestCase):
    def test_all_seven_mixed_requests_reach_speed_target_but_three_miss_fidelity(self):
        data = read_report(WIDE / "p12-mixed.json.gz")
        rows = audit(data, load_plan(PLAN, []), load_pinned_settings(PAIR))
        self.assertEqual((data["repeats"], data["pattern"], data["idle_seconds"]), (5, "alternating", 0))
        self.assertEqual(data["measurements"]["npu"]["cpu_affinity"], [4, 5, 6, 7])
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(row["speedup"] >= 2 for row in rows))
        self.assertFalse(any(row["fidelity"]["decision_mismatches"] for row in rows))
        self.assertEqual([row["id"] for row in rows if not row["passes_every_question_and_speed"]],
                         ["typed-five", "typed-630", "typed-352"])
        self.assertEqual(sum(len(row["questions_outside_one_percent"]) for row in rows), 6)

    def test_two_intermediate_lengths(self):
        settings = load_pinned_settings(PAIR)
        self.assertEqual(settings["routing_buckets"], [56, 192, 200, 288, 352, 448, 640, 1024])
        self.assertEqual(settings["resident_session_limit"], 9)
        ten = load_pinned_settings(REPORTS / "resident-2026-12-12/p19-mixed.json.gz")
        for key in ("checkpoint_sha256", "arm_head_sha256", "per_question", "sustained",
                    "mapped_checkpoint", "selected_head"):
            self.assertEqual(settings[key], ten[key])
        first, second = settings["shared_contexts"]
        self.assertEqual(second, ten["shared_contexts"][-1])
        for prefix in ("build", "verification"):
            self.assertEqual(first[prefix + "_sha256"], sha256_file(WIDE / "wide-pinned-v12" / (prefix + ".json")))
        data = read_report(PAIR)
        rows = audit(data, load_plan(PLAN, ["typed-630", "typed-352"]), settings)
        npu = data["measurements"]["npu"]
        self.assertEqual(npu["counters"]["bucket_calls"], {"640": 20, "352": 20})
        self.assertEqual(npu["cpu_affinity"], [4, 5, 6, 7])
        self.assertEqual(data["repeats"], 3)
        self.assertTrue(all(row["speedup"] >= 2 for row in rows))
        self.assertEqual(sum(len(row["questions_outside_one_percent"]) for row in rows), 5)
        self.assertFalse(any(row["fidelity"]["decision_mismatches"] for row in rows))
