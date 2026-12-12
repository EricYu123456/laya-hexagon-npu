"""Replay the Rubik Pi ten-session measurements with the standard library and NumPy."""
import json
from pathlib import Path
import unittest

from audit_pinned import audit, read_report, selection_times
from benchmark_fidelity import sha256_file
from benchmark_latency import load_pinned_settings, load_plan


REPORTS = Path(__file__).resolve().parents[1] / "reports"
DATA = REPORTS / "resident-2026-12-12"
MIXED = DATA / "p19-mixed.json.gz"
ROUTES = [56, 192, 200, 288, 384, 448, 512, 768, 1024]
SHORT = ["alarm", "refund", "card-route"]


class ResidentReportTests(unittest.TestCase):
    def test_receipts_cover_every_pinned_length(self):
        settings = load_pinned_settings(MIXED)
        self.assertEqual(settings["routing_buckets"], ROUTES)
        self.assertEqual(sorted(map(int, settings["models"])), sorted([168, *ROUTES]))
        self.assertEqual(settings["resident_session_limit"], 10)
        for key in ("mapped_checkpoint", "selected_head", "per_question", "sustained"):
            self.assertIs(settings[key], True)
        arm = load_pinned_settings(REPORTS / "arm-2026-12-12/seven-arm-1.json.gz")
        self.assertEqual(settings["arm_head_sha256"], arm["arm_head_sha256"])
        folders = [REPORTS / "transitions-2026-12-12/shared-long-v3", DATA / "extra-pinned-v9",
                   REPORTS / "arm-2026-12-12/short-pinned-v7"]
        for folder, group in zip(folders, settings["shared_contexts"], strict=True):
            receipt = folder / "verification.json"
            verified = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(group["verification_sha256"], sha256_file(receipt))
            self.assertEqual(group["build_sha256"], sha256_file(folder / "build.json"))
            self.assertEqual(verified["build_sha256"], group["build_sha256"])
            graphs = {str(b): settings["models"][str(b)] for b in group["buckets"]}
            self.assertEqual(verified["graph_sha256"], graphs)
            self.assertEqual(set(verified["probes"]), set(graphs))

    def test_mixed_and_paused_requests(self):
        settings = load_pinned_settings(MIXED)
        for name, subset, delay, passing, changed in [
            ("mixed", [], 0, [*SHORT, "long-action"], 15),
            ("idle-1", SHORT, 1, ["refund", "card-route"], 10),
        ]:
            with self.subTest(run=name):
                data = read_report(DATA / f"p19-{name}.json.gz")
                cases = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", subset)
                rows = audit(data, cases, settings)
                self.assertEqual([row["id"] for row in rows if row["passes_every_question_and_speed"]], passing)
                self.assertFalse(any(row["fidelity"]["decision_mismatches"] for row in rows))
                self.assertEqual((data["pattern"], data["repeats"], data["idle_seconds"]), ("alternating", 5, delay))
                npu = data["measurements"]["npu"]
                self.assertEqual(npu["cpu_affinity"], [4, 5, 6, 7])
                self.assertNotIn("168", npu["counters"]["bucket_calls"])
                self.assertEqual(selection_times(npu["order"])["changed_ms"]["count"], changed)
