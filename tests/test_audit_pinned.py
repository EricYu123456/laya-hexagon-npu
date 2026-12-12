"""Check that the offline replay rejects inconsistent samples and graph usage."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audit_pinned import audit, read_report, selection_times, trace_summary
from benchmark_latency import EncoderTrace, load_pinned_settings, load_plan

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

    def test_trace_measures_only_outer_spans_and_removes_hooks(self):
        import torch
        encoder = torch.nn.Identity()
        initial = SimpleNamespace(ru_minflt=10, ru_majflt=3)
        final = SimpleNamespace(ru_minflt=20, ru_majflt=4)
        trace = EncoderTrace(encoder)
        with self.assertRaisesRegex(ValueError, "encoder hooks"):
            trace.finish(1, 2, initial, final)
        with patch("benchmark_latency.time.perf_counter_ns", side_effect=[2_000_000, 3_000_000, 5_000_000]):
            encoder(1)
            encoder(2)
        self.assertEqual(trace.finish(1_000_000, 9_000_000, initial, final), {
            "encoder_calls": 2, "cpu_split_ms": {"before_encoder": 1., "after_encoder": 4.},
            "page_faults": {"minor": 10, "major": 1},
        })
        trace.reset()
        trace.close()
        encoder(3)
        self.assertEqual(trace.entries, 0)

    def test_audit_requires_complete_and_disjoint_traces_on_both_backends(self):
        data = deepcopy(self.data)
        data["trace_encoder"] = True
        self.assertRaisesRegex(ValueError, "trace", audit, data, self.plan)
        for worker in data["measurements"].values():
            for row in worker["order"]:
                row.update(encoder_calls=1, cpu_split_ms={"before_encoder": 0.1, "after_encoder": 1.0},
                           page_faults={"minor": 22, "major": 0})
        audit(data, self.plan)
        self.assertEqual(trace_summary(self.data), {})
        for backend in ("cpu", "npu"):
            summary = trace_summary(data)[backend]["alarm"]
            self.assertEqual(summary["predictions"], 18)
            self.assertEqual(summary["minor_faults"], 18 * 22)
            self.assertEqual(summary["major_faults"], 0)
            self.assertEqual(summary["median_before_encoder_ms"], 0.1)
            self.assertEqual(summary["median_after_encoder_ms"], 1)
            self.assertGreater(summary["median_encoder_ms"], 0)
        for backend, field, value in [
            ("cpu", "page_faults", {"major": -1, "minor": 0}),
            ("cpu", "encoder_calls", 0),
            ("cpu", "cpu_split_ms", {"before_encoder": -1, "after_encoder": 1}),
            ("npu", "cpu_split_ms", {"before_encoder": 0, "after_encoder": float("nan")}),
        ]:
            row = data["measurements"][backend]["order"][0]
            original, row[field] = row[field], value
            self.assertRaisesRegex(ValueError, "trace", audit, data, self.plan)
            row[field] = original
        npu = data["measurements"]["npu"]["order"][0]
        npu["cpu_split_ms"]["after_encoder"] = npu["timing_ms"]["other"]
        self.assertRaisesRegex(ValueError, "trace", audit, data, self.plan)
        data.pop("trace_encoder")
        self.assertRaisesRegex(ValueError, "without trace_encoder", audit, data, self.plan)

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

    def test_summary_accepts_float_noise_but_rejects_rounded_values_or_changed_gates(self):
        data = deepcopy(self.data)
        metrics = data["summary"][0]["fidelity"]["total_variation"]
        metrics["mean"] += 1e-15
        audit(data, self.plan)
        metrics["mean"] += 1e-9
        self.assertRaises(ValueError, audit, data, self.plan)
        data = deepcopy(self.data)
        data["summary"][0]["passes"] = not data["summary"][0]["passes"]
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
