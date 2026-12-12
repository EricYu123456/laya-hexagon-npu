"""Recompute graph selection on the mixed-question Pi runs and HTTP replay."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import unittest

from benchmark_latency import compare, load_plan
from benchmark_probes import expected_bucket_calls


REPORTS = Path(__file__).resolve().parents[1] / "reports"
ROUTING = REPORTS / "routing-2026-12-12"


def read(name):
    with gzip.open(ROUTING / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


class RoutingReportTests(unittest.TestCase):
    def test_routed_outputs_and_actual_graph_calls(self):
        cases = load_plan(REPORTS / "evaluation-plans/pi-latency-mixed-questions.json", [])
        results = []
        for enabled in (False, True):
            data = read(f"per-question-{int(enabled)}")
            npu = data["measurements"]["npu"]
            assets = npu["assets"]
            counters = npu["counters"]
            self.assertIs(assets.get("per_question", False), enabled)
            self.assertIs(counters.get("per_question", False), enabled)
            self.assertEqual(data["summary"], compare(cases, data["measurements"]["cpu"], npu))
            self.assertEqual(data["repeats"], 5)
            self.assertEqual(data["measured_session_loads"], 0)
            self.assertEqual((counters["session_creations"], counters["session_evictions"]), (6, 0))
            self.assertEqual((counters["npu_calls"], counters["cpu_fallbacks"]), (90, 0))
            self.assertEqual([r["case"] for r in npu["order"]], [c["id"] for c in cases] * 6)
            total = Counter()
            for row in npu["order"]:
                record = npu["records"][row["case"]]
                expected = expected_bucket_calls(record["tokens"], assets["supported_buckets"], per_question=enabled)
                self.assertEqual(row["bucket_calls"], expected)
                self.assertEqual(row["session_loads"], 0)
                total.update(expected)
            self.assertEqual(dict(total), counters["bucket_calls"])
            results.append({k: (v["tokens"], v["result"]) for k, v in npu["records"].items()})
        self.assertEqual(results[0], results[1])

    def test_http_replayed_standalone_outputs_and_rejected_invalid_inputs(self):
        service = read("service-per-question")
        standalone = read("per-question-npu")
        with gzip.open(ROUTING / "per-question-npu.json.gz", "rb") as stream:
            self.assertEqual(service["expected_npu_sha256"], hashlib.sha256(stream.read()).hexdigest())
        self.assertEqual(service["suite_sha256"], standalone["suite_sha256"])
        self.assertTrue(service["integration_passed"] and service["long_short_transition_verified"])
        self.assertEqual(len(service["records"]), 10)
        self.assertEqual(len(standalone["records"]), 10)
        before, after = service["health_before"], service["health_after"]
        self.assertEqual(after["npu_calls"] - before["npu_calls"], 15)
        for snapshot in (before, after):
            self.assertTrue(snapshot["per_question"])
            self.assertEqual(snapshot["session_creations"], 6)
            self.assertEqual((snapshot["session_evictions"], snapshot["cpu_fallbacks"]), (0, 0))
        for row, expected in zip(service["records"], standalone["records"]):
            self.assertEqual(row["id"], expected["id"])
            self.assertEqual(row["http_status"], 200)
            for field in ("answers", "usage", "model"):
                self.assertEqual(row["output"].get(field), expected["output"].get(field))
            calls = expected_bucket_calls(expected["tokens"], after["supported_buckets"], per_question=True)
            self.assertEqual(row["accelerator_delta"]["bucket_calls"], calls)
        self.assertEqual(len(service["invalid_requests"]), 5)
        for row in service["invalid_requests"]:
            self.assertEqual(row["http_status"], 422)
            self.assertEqual(row["accelerator_delta"]["npu_calls"], 0)
            self.assertEqual(row["accelerator_delta"]["bucket_calls"], {})
