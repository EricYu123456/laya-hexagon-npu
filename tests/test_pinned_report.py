"""Recompute the published six-session comparison without QNN or model weights."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import unittest

from benchmark_fidelity import sha256_file
from benchmark_latency import check_pinned_settings, compare, load_pinned_settings, load_plan
from benchmark_probes import expected_bucket_calls


ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / "reports/pinned-2026-12-12"
PREVIOUS = ROOT / "reports/switch-2026-12-12"


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


class PinnedReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_plan(ROOT / "reports/evaluation-plans/pi-latency-all.json", [])
        cls.report = read_report(PINNED / "six-mixed-v4.json.gz")
        cls.npu = cls.report["measurements"]["npu"]

    def test_paired_medians_fidelity_and_prior_results(self):
        rows = compare(self.cases, self.report["measurements"]["cpu"], self.npu)
        self.assertEqual(rows, self.report["summary"])
        self.assertEqual(sum(row["passes_every_question_and_speed"] for row in rows), 3)
        self.assertEqual(sum(len(row["questions_outside_one_percent"]) for row in rows), 6)
        prior = {}
        for name in ["mixed-shared-v3", "selected-v1"]:
            prior.update(read_report(PREVIOUS / (name + ".json.gz"))["measurements"]["npu"]["records"])
        for key, row in self.npu["records"].items():
            self.assertEqual(row["result"], prior[key]["result"])
            self.assertEqual(row["tokens"], prior[key]["tokens"])

    def test_alternating_calls_and_session_lifetime(self):
        cycle = [case["id"] for case in self.cases]
        self.assertEqual(self.report["repeats"], 5)
        self.assertEqual(self.report["pattern"], "alternating")
        for worker in self.report["measurements"].values():
            self.assertEqual([row["case"] for row in worker["order"]], cycle * 6)
            for index, row in enumerate(worker["order"]):
                self.assertEqual(row["warmup"], index < len(cycle))
            for key, record in worker["records"].items():
                elapsed = [row["elapsed_ms"] for row in worker["order"] if row["case"] == key]
                self.assertEqual(elapsed, [record["first_predict_ms"], *record["samples_ms"]])
        total = Counter()
        buckets = [64, 192, 256, 384, 768, 1024]
        for row in self.npu["order"]:
            tokens = self.npu["records"][row["case"]]["tokens"]
            self.assertEqual(row["bucket_calls"], expected_bucket_calls(tokens, buckets))
            self.assertEqual((row["session_loads"], row["session_load_ms"]), (0, 0))
            total.update(row["bucket_calls"])
        counters = self.npu["counters"]
        self.assertEqual(counters["session_creations"], 6)
        self.assertEqual(counters["session_evictions"], 0)
        self.assertEqual(counters["bucket_calls"], dict(total))
        self.assertEqual((counters["npu_calls"], counters["cpu_fallbacks"]), (sum(total.values()), 0))
        self.assertIs(counters["backend_fingerprint"]["cpu_ep_fallback"], False)
        self.assertEqual(sorted(map(int, total)), buckets)

    def test_receipts_match_the_measured_graphs(self):
        assets = self.npu["assets"]
        covered = []
        for group in assets["shared_contexts"]:
            widths = group["buckets"]
            folder = PINNED / f"split-{widths[0]}" if len(widths) == 1 else PREVIOUS
            receipt = folder / "verification.json"
            self.assertEqual(sha256_file(receipt), group["verification_sha256"])
            evidence = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(evidence["build_sha256"], sha256_file(folder / "build.json"))
            self.assertEqual(group["build_sha256"], evidence["build_sha256"])
            self.assertEqual(sorted(map(int, evidence["graph_sha256"])), widths)
            for width in widths:
                self.assertEqual(evidence["graph_sha256"][str(width)], assets["models"][str(width)]["sha256"])
                self.assertEqual(len(evidence["probes"][str(width)]), 3)
            covered.extend(widths)
        self.assertEqual(sorted(covered), assets["supported_buckets"])

    def test_reproduction_requires_the_pinned_deployment_and_matching_flags(self):
        expected = load_pinned_settings(PINNED / "six-mixed-v4.json.gz")
        assets = copy.deepcopy(self.npu["assets"])
        counters = self.npu["counters"]
        assets["shared_contexts"][0]["directory"] = "/other/board"
        check_pinned_settings(assets, counters, expected)
        with self.assertRaisesRegex(ValueError, "sustained"):
            check_pinned_settings({**assets, "sustained": True}, {**counters, "sustained": True}, expected)
        with self.assertRaisesRegex(ValueError, "sustained"):
            check_pinned_settings(assets, counters, {**expected, "sustained": True})
        with self.assertRaisesRegex(ValueError, "sustained"):
            check_pinned_settings({**assets, "sustained": True}, counters, expected)
        for key in ("selected_head", "mapped_checkpoint", "per_question"):
            with self.assertRaisesRegex(ValueError, key):
                check_pinned_settings({**assets, key: not assets.get(key)}, counters, expected)
        for key in ("manifest_canonical_sha256", "checkpoint_sha256"):
            with self.assertRaisesRegex(ValueError, key):
                check_pinned_settings({**assets, key: "changed"}, counters, expected)
        for key, value in [("session_creations", 5), ("resident_session_limit", 1), ("session_evictions", 1)]:
            with self.assertRaisesRegex(ValueError, "pinned"):
                check_pinned_settings(assets, {**counters, key: value}, expected)
        with self.assertRaisesRegex(ValueError, "pinned"):
            check_pinned_settings({**assets, "shared_contexts": []}, counters, expected)
        assets["shared_contexts"][0]["verification_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "shared_contexts"):
            check_pinned_settings(assets, counters, expected)
