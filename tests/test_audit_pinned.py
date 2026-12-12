"""Check that the offline replay rejects inconsistent samples and graph usage."""
from copy import deepcopy
from pathlib import Path
import unittest

from audit_pinned import audit, read_report, selection_times
from benchmark_latency import load_pinned_settings, load_plan

REPORTS = Path(__file__).resolve().parents[1] / "reports"
TRANSITIONS = REPORTS / "transitions-2026-12-12"
REFERENCE = REPORTS / "pinned-2026-12-12/six-mixed-v4.json.gz"


class PinnedAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan(REPORTS / "evaluation-plans/pi-latency-transitions.json", [])
        cls.data = read_report(TRANSITIONS / "transitions-six.json.gz")
        cls.settings = load_pinned_settings(REFERENCE)

    def test_replay_against_separate_reference(self):
        rows = audit(self.data, self.plan, self.settings)
        self.assertEqual(sum(row["passes_every_question_and_speed"] for row in rows), 3)
        plan = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", [])
        self.assertEqual(len(audit(read_report(REFERENCE), plan)), 7)
        self.assertRaises(ValueError, audit, self.data, self.plan[1:])
        self.assertRaises(ValueError, audit, self.data, self.plan, dict(self.settings, per_question=True))

    def test_selection_statistics_exclude_ambiguous_multi_question_requests(self):
        order = self.data["measurements"]["npu"]["order"]
        timing = selection_times(order)
        self.assertEqual(timing["changed_ms"]["count"], 90)
        self.assertEqual(timing["repeated_ms"]["count"], 18)
        self.assertEqual(timing["unclassified_requests"], 0)
        self.assertAlmostEqual(timing["changed_ms"]["p50"], 0.0071, places=4)
        synthetic = [dict(warmup=False, bucket_calls=counts, timing_ms={"selection": 0.01}) for counts in
                     ({"64": 1}, {"192": 2}, {"64": 1}, {"64": 1, "192": 1}, {"64": 1}, {"64": 1})]
        result = selection_times(synthetic)
        self.assertEqual(result["unclassified_requests"], 4)
        self.assertEqual(result["changed_ms"]["count"], 1)
        self.assertEqual(result["repeated_ms"]["count"], 1)

    def test_reject_missing_calls_and_mistimed_samples(self):
        for key, value in [("elapsed_ms", -1), ("idle_seconds", 1), ("session_load_ms", 0.1),
                           ("bucket_calls", {"64": 7}), ("timing_ms", {"other": 1})]:
            with self.subTest(key=key):
                data = deepcopy(self.data)
                data["measurements"]["npu"]["order"][-1][key] = value
                self.assertRaises(ValueError, audit, data, self.plan)
        data = deepcopy(self.data)
        data["measurements"]["cpu"]["order"].pop()
        self.assertRaises(ValueError, audit, data, self.plan)
        data = deepcopy(self.data)
        data["measurements"]["cpu"]["records"]["alarm"]["samples_ms"][0] += 1
        self.assertRaises(ValueError, audit, data, self.plan)

    def test_reject_changed_gate_totals_or_matrix(self):
        for key in ("all_questions_and_speed_pass", "measured_session_loads"):
            data = deepcopy(self.data)
            data[key] = True
            self.assertRaises(ValueError, audit, data, self.plan)
        data = deepcopy(self.data)
        data["transitions"][0]["predict_median_ms"] += 0.5
        self.assertRaises(ValueError, audit, data, self.plan)
        data = deepcopy(self.data)
        data["measurements"]["npu"]["counters"]["cpu_fallbacks"] = 1
        self.assertRaises(ValueError, audit, data, self.plan)
