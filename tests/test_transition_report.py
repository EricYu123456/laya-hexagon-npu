"""Replay the physical Pi length transitions and idle comparisons on CPU."""
from collections import Counter
import gzip
import json
from pathlib import Path
import unittest

from benchmark_fidelity import json_hash, sha256_file
from benchmark_latency import (
    compare, load_pinned_settings, load_plan, pinned_settings, transition_cycle, transition_summary,
)

ROOT = Path(__file__).resolve().parents[1] / "reports"
REPORT = ROOT / "transitions-2026-12-12"
PINNED = ROOT / "pinned-2026-12-12/six-mixed-v4.json.gz"


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class TransitionReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_pinned_settings(PINNED)
        cls.previous = read_report(PINNED)["measurements"]["npu"]["records"]

    def checked_measurements(self, data, cases):
        cpu = data["measurements"]["cpu"]
        npu = data["measurements"]["npu"]
        self.assertEqual(compare(cases, cpu, npu), data["summary"])
        self.assertEqual(npu["counters"]["cpu_fallbacks"], 0)
        self.assertEqual(npu["counters"]["session_creations"], 6)
        self.assertEqual(npu["counters"]["session_evictions"], 0)
        self.assertEqual(data["backend_order"], ["npu", "cpu"])
        self.assertEqual([r["case"] for r in cpu["order"]], [r["case"] for r in npu["order"]])
        for worker in (cpu, npu):
            self.assertEqual(worker["cpu_affinity"], [4, 5, 6, 7])
            for key, record in worker["records"].items():
                samples = [r["elapsed_ms"] for r in worker["order"] if r["case"] == key]
                self.assertEqual(samples, [record["first_predict_ms"], *record["samples_ms"]])
        for row in npu["order"]:
            self.assertEqual((row["session_loads"], row["session_load_ms"]), (0, 0))
            if "timing_ms" in row:
                self.assertAlmostEqual(sum(row["timing_ms"].values()), row["elapsed_ms"])
                self.assertGreaterEqual(min(row["timing_ms"].values()), 0)
        return npu

    def test_all_ordered_pairs_and_same_destination_deltas(self):
        data = read_report(REPORT / "transitions-six.json.gz")
        cases = load_plan(ROOT / "evaluation-plans/pi-latency-transitions.json", [])
        npu = self.checked_measurements(data, cases)
        self.assertEqual(pinned_settings(npu["assets"], npu["counters"]), self.reference)
        self.assertEqual(data["expected_pinned_settings_sha256"], json_hash(self.reference))
        self.assertEqual(data["repeats"], 3)
        self.assertEqual(data["pattern"], "transitions")
        cycle = [case["id"] for case in cases]
        expected = cycle + [key for r in range(3) for key in transition_cycle(cycle, r)]
        self.assertEqual([row["case"] for row in npu["order"]], expected)
        self.assertEqual([row["warmup"] for row in npu["order"]], [True] * 6 + [False] * 108)
        self.assertEqual(transition_summary(npu, 3), data["transitions"])
        buckets = [int(next(iter(item["bucket_calls"]))) for item in npu["order"]]
        pairs = Counter(zip(buckets[5:], buckets[6:]))
        self.assertEqual(pairs, {(a, b): 3 for a in buckets[:6] for b in buckets[:6]})

    def test_idle_samples_preserve_outputs_and_use_identical_pause_rules(self):
        for delay in (0, 1, 10):
            data = read_report(REPORT / f"idle-{delay}.json.gz")
            selection = ["alarm", "refund", "card-route"] if delay else []
            cases = load_plan(ROOT / "evaluation-plans/pi-latency-all.json", selection)
            npu = self.checked_measurements(data, cases)
            self.assertEqual(pinned_settings(npu["assets"], npu["counters"]), self.reference)
            self.assertEqual(data["idle_seconds"], delay)
            for worker in data["measurements"].values():
                self.assertEqual([r["case"] for r in worker["order"]], [c["id"] for c in cases] * 6)
                for index, row in enumerate(worker["order"]):
                    self.assertEqual(row["idle_seconds"], 0 if index < len(cases) else delay)
            for key, record in npu["records"].items():
                self.assertEqual(record["result"], self.previous[key]["result"])

    def test_long_pair_uses_verified_shared_weights_and_preserves_outputs(self):
        data = read_report(REPORT / "six-mixed-shared.json.gz")
        cases = load_plan(ROOT / "evaluation-plans/pi-latency-all.json", [])
        npu = self.checked_measurements(data, cases)
        for key, record in npu["records"].items():
            self.assertEqual(record["result"], self.previous[key]["result"])
        folder = REPORT / "shared-long-v3"
        group = npu["assets"]["shared_contexts"][-1]
        self.assertEqual(group["buckets"], [768, 1024])
        self.assertEqual(group["verification_sha256"], sha256_file(folder / "verification.json"))
        verification = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
        self.assertEqual(verification["build_sha256"], sha256_file(folder / "build.json"))
        self.assertEqual(verification["build_sha256"], group["build_sha256"])
        for width in ("768", "1024"):
            self.assertEqual(len(verification["probes"][width]), 3)
            self.assertEqual(verification["graph_sha256"][width], self.reference["models"][width])
