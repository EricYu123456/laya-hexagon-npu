"""Check that the offline replay rejects inconsistent samples and graph usage."""
from copy import deepcopy
from pathlib import Path
import unittest

from audit_pinned import audit, read_report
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
