"""Replay the resident graph comparison and check the paired deployment receipts."""
import json
from pathlib import Path
import unittest

from audit_pinned import audit, read_report
from benchmark_fidelity import sha256_file
from benchmark_latency import load_pinned_settings, load_plan
from reports.compare_answers import compare, records


REPORTS = Path(__file__).resolve().parents[1] / "reports"
BOUNDED = REPORTS / "bounded-2026-12-12"
REFERENCE = REPORTS / "pinned-2026-12-12/six-mixed-v4.json.gz"
CANDIDATE = BOUNDED / "six-mixed-v5.json.gz"


class BoundedReportTests(unittest.TestCase):
    def test_paired_results_and_locked_deployment(self):
        previous = records(REFERENCE.parent / "qualification.tar.gz")
        candidate = records(BOUNDED / "qualification.tar.gz")
        paired = compare(previous, candidate)
        self.assertEqual(paired, json.loads((BOUNDED / "paired.json").read_text(encoding="utf-8")))
        counts = paired["all"]
        self.assertEqual((counts["newly_passing"], counts["newly_failing"], counts["failed_both"]), (98, 78, 326))
        self.assertEqual((counts["after"]["mismatches"], counts["after"]["misses"]), (19, 404))
        plan = candidate["qualification-plan.json"]
        settings = load_pinned_settings(CANDIDATE)
        self.assertEqual(plan["graph_sha256_by_bucket"], settings["models"])
        self.assertEqual(plan["checkpoint_sha256"], settings["checkpoint_sha256"])
        for group, receipt in zip(settings["shared_contexts"], plan["shared_contexts"], strict=True):
            self.assertEqual(group["verification_sha256"], receipt["verification_sha256"])

    def test_seven_cases_and_two_samples_from_the_same_nine_suites(self):
        seven = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", [])
        nine = load_plan(REPORTS / "evaluation-plans/pi-latency-suites.json", [])
        for path, plan, expected, passing in [
            (CANDIDATE, seven, CANDIDATE, 3),
            (BOUNDED / "suites-original.json.gz", nine, REFERENCE, 7),
            (BOUNDED / "suites-bound.json.gz", nine, CANDIDATE, 7),
        ]:
            with self.subTest(path=path):
                report = read_report(path)
                rows = audit(report, plan, load_pinned_settings(expected))
                self.assertEqual(sum(r["passes_every_question_and_speed"] for r in rows), passing)
                self.assertFalse(any(r["fidelity"]["decision_mismatches"] for r in rows))
                if plan == nine:
                    self.assertTrue(all(r["speedup"] >= 2 for r in rows))
                    self.assertEqual([r["id"] for r in rows if r["questions_outside_one_percent"]],
                                     ["long-input", "massive-zh-TW"])
                self.assertEqual(report["measurements"]["npu"]["cpu_affinity"], [4, 5, 6, 7])
                self.assertEqual(report["repeats"], 5 if plan == seven else 3)

    def test_probe_evidence_covers_all_six_graphs(self):
        settings = load_pinned_settings(CANDIDATE)
        assets = read_report(CANDIDATE)["measurements"]["npu"]["assets"]
        self.assertIn("bounded_divided_residuals", assets["manifest"])
        self.assertNotIn("bounded_divided_residuals", read_report(REFERENCE)["measurements"]["npu"]["assets"]["manifest"])
        folders = ["shared-bound-4", "shared-bound-long"]
        for folder, group in zip(folders, settings["shared_contexts"], strict=True):
            build = BOUNDED / folder / "build.json"
            receipt = BOUNDED / folder / "verification.json"
            self.assertEqual(group["build_sha256"], sha256_file(build))
            self.assertEqual(group["verification_sha256"], sha256_file(receipt))
            verified = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(verified["build_sha256"], group["build_sha256"])
            graphs = {str(b): settings["models"][str(b)] for b in group["buckets"]}
            self.assertEqual(verified["graph_sha256"], graphs)
            self.assertEqual(json.loads(build.read_text(encoding="utf-8"))["graph_sha256"], graphs)
            self.assertEqual(set(verified["probes"]), set(graphs))
            for probes in verified["probes"].values():
                self.assertEqual(len(probes), 3)
