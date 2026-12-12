"""Replay the Rubik Pi ten-session measurements with the standard library and NumPy."""
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile
import unittest

from audit_pinned import audit, read_report, selection_times, trace_summary
from benchmark_fidelity import below_one_percent, decision_metrics, sha256_file
from benchmark_latency import load_pinned_settings, load_plan
from npu.plan_buckets import plan
from npu.profile_buckets import encoder_costs, read_profile, summarize
from reports.compare_answers import compare, records
from summarize_external import numeric_equal
from verify_service import session_counters


REPORTS = Path(__file__).resolve().parents[1] / "reports"
DATA = REPORTS / "resident-2026-12-12"
MIXED = DATA / "p19-mixed.json.gz"
ROUTES = [56, 192, 200, 288, 384, 448, 512, 768, 1024]
SHORT = ["alarm", "refund", "card-route"]


class ResidentReportTests(unittest.TestCase):
    def test_qualification_matches_the_timed_candidate_and_preserves_each_input(self):
        baseline = records(REPORTS / "pinned-2026-12-12/qualification.tar.gz")
        candidate = records(DATA / "qualification.tar.gz")
        paired = compare(baseline, candidate)
        self.assertTrue(numeric_equal(paired, json.loads((DATA / "paired.json").read_text(encoding="utf-8"))))
        counts = paired["all"]
        self.assertEqual((counts["questions"], counts["newly_passing"], counts["newly_failing"]), (3263, 2, 0))
        self.assertEqual((counts["after"]["mismatches"], counts["after"]["misses"]), (14, 422))
        settings = load_pinned_settings(MIXED)
        plan = candidate["qualification-plan.json"]
        self.assertEqual(plan["graph_sha256_by_bucket"], settings["models"])
        for key in ("checkpoint_sha256", "arm_head_sha256", "selected_head", "per_question",
                    "sustained", "mapped_checkpoint", "resident_session_limit", "routing_buckets"):
            self.assertEqual(settings[key], plan[key])
        for group, receipt in zip(settings["shared_contexts"], plan["shared_contexts"], strict=True):
            for key in group:
                self.assertEqual(group[key], receipt[key])

        changes, native = [], []
        for entry in plan["suites"]:
            run = candidate[entry["candidate"]]
            stats = run["accelerator_stats_after_measurement"]
            self.assertEqual((stats["session_creations"], stats["session_evictions"], stats["cpu_fallbacks"]),
                             (10, 0, 0))
            old = baseline[entry["candidate"]]["records"]
            for probe, previous, current in zip(candidate[entry["suite"]], old, run["records"], strict=True):
                native.extend(current["decisions"].values())
                for key, question in probe["questions"].items():
                    changes.append(decision_metrics(question, previous["output"]["answers"][key],
                                                    current["output"]["answers"][key]))
        self.assertEqual(sum(m["decision_mismatch"] for m in changes), 1)
        self.assertLess(max(m["total_variation"] for m in changes), 0.000273)
        self.assertEqual(sum(not below_one_percent(m["total_variation"]) for m in native), 416)

    def test_live_http_responses_and_counters_match_the_qualified_configuration(self):
        report = read_report(DATA / "p19-http.json.gz")
        self.assertTrue(report["passed"] and report["no_reloads_verified"])
        self.assertTrue(report["long_short_transition_verified"])
        before, after = report["health_before"], report["health_after"]
        settings = load_pinned_settings(MIXED)
        for snapshot in (before, after):
            for key in ("routing_buckets", "arm_head_sha256", "per_question", "sustained"):
                self.assertEqual(snapshot[key], settings[key])
            self.assertEqual((snapshot["session_creations"], snapshot["session_evictions"]), (10, 0))
            self.assertEqual(snapshot["cpu_fallbacks"], 0)
        self.assertEqual(session_counters(before), session_counters(after))
        self.assertEqual(after["npu_calls"] - before["npu_calls"], 15)
        self.assertEqual(len(report["invalid_requests"]), 5)
        for rejected in report["invalid_requests"]:
            self.assertEqual((rejected["http_status"], rejected["accelerator_delta"]["npu_calls"]), (422, 0))
        with tarfile.open(DATA / "qualification.tar.gz", "r:gz") as archive:
            raw = archive.extractfile("supplementary-development-npu.json").read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), report["expected_npu_sha256"])
        self.assertEqual(len(report["records"]), 10)
        for row, reference in zip(report["records"], json.loads(raw)["records"], strict=True):
            self.assertTrue(row["npu_execution_verified"])
            self.assertEqual(row["id"], reference["id"])
            self.assertEqual(row["expected_bucket_calls"], reference["expected_bucket_calls"])
            for key in ("answers", "usage", "model"):
                self.assertEqual(row["output"][key], reference["output"][key])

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

    def test_short_input_mixed_questions_and_fixed_suite_samples(self):
        settings = load_pinned_settings(MIXED)
        for name, plan, repeats, misses in [
            ("tiny", "short", 5, []),
            ("suites", "suites", 3, ["long-input", "massive-zh-TW"]),
            ("varied", "mixed-questions", 5, ["tracing", "customer-long"]),
        ]:
            with self.subTest(run=name):
                data = read_report(DATA / f"p19-{name}.json.gz")
                cases = load_plan(REPORTS / f"evaluation-plans/pi-latency-{plan}.json", [])
                rows = audit(data, cases, settings)
                self.assertTrue(all(row["speedup"] >= 2 for row in rows))
                self.assertFalse(any(row["fidelity"]["decision_mismatches"] for row in rows))
                self.assertEqual([r["id"] for r in rows if r["questions_outside_one_percent"]], misses)
                self.assertEqual((data["pattern"], data["repeats"], data["idle_seconds"]),
                                 ("alternating", repeats, 0))
                npu = data["measurements"]["npu"]
                self.assertEqual(npu["cpu_affinity"], [4, 5, 6, 7])
                if name == "varied":
                    self.assertTrue(all(len(r["bucket_calls"]) == 2 for r in npu["order"]))

    def test_all_directed_transitions_with_no_skips(self):
        run = read_profile(DATA / "p19-transitions.json.gz")
        self.assertEqual(run["settings"], load_pinned_settings(DATA / "p19-aligned-control.json.gz"))
        self.assertEqual(run["rounds"], 3)
        self.assertEqual(run["cpu_affinity"], [4, 5, 6, 7])
        self.assertEqual(set(run["output_sha256"]), set(run["settings"]["models"]))
        metrics = summarize(run)
        changed = metrics["selection_ms"]["changed"]
        self.assertEqual(changed["count"], 270)
        self.assertEqual(metrics["selection_ms"]["repeated"]["count"], 30)
        self.assertAlmostEqual(changed["p50"], 0.024687)
        self.assertAlmostEqual(changed["p95"], 0.02844175)
        times = encoder_costs(run)
        self.assertLess(times[192], times[168])
        result = plan([[166], [51, 47], [199]], list(times), 4, encoder_ns=times, per_question=True)
        self.assertEqual(result["buckets"], [56, 192, 200, 1024])

    def test_skip_control_uses_the_same_ten_sessions_and_answers(self):
        plan = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", SHORT)
        expected = load_pinned_settings(MIXED)
        answers = read_report(DATA / "p19-idle-1.json.gz")["measurements"]["npu"]["records"]
        times = {}
        for mode, graph in [("idle-1", "192"), ("aligned-control", "168")]:
            data = read_report(DATA / f"p19-{mode}.json.gz")
            if graph == "168":
                expected.pop("routing_buckets")
            audit(data, plan, expected)
            self.assertEqual((data["repeats"], data["idle_seconds"], data["pattern"]), (5, 1, "alternating"))
            npu = data["measurements"]["npu"]
            for key in SHORT:
                self.assertEqual(npu["records"][key]["result"], answers[key]["result"])
            alarm = [r for r in npu["order"] if r["case"] == "alarm" and not r["warmup"]]
            self.assertTrue(all(r["bucket_calls"] == {graph: 1} for r in alarm))
            times[graph] = median(r["timing_ms"]["run"] for r in alarm)
        self.assertGreater(times["168"] - times["192"], 50)

    def test_traces_replay_the_same_three_answers_without_major_faults(self):
        expected = load_pinned_settings(MIXED)
        answers = read_report(DATA / "p19-idle-1.json.gz")["measurements"]["npu"]["records"]
        plan = load_plan(REPORTS / "evaluation-plans/pi-latency-all.json", SHORT)
        for delay, passed in [(0, 2), (1, 1)]:
            data = read_report(DATA / f"p19-trace-{delay}.json.gz")
            rows = audit(data, plan, expected)
            self.assertEqual(sum(r["passes_every_question_and_speed"] for r in rows), passed)
            self.assertEqual((data["idle_seconds"], data["repeats"], data["pattern"]), (delay, 5, "alternating"))
            trace = trace_summary(data)
            for backend in ("npu", "cpu"):
                self.assertEqual(set(trace[backend]), set(SHORT))
                for row in trace[backend].values():
                    self.assertEqual((row["predictions"], row["major_faults"]), (5, 0))
            for key in SHORT:
                self.assertEqual(data["measurements"]["npu"]["records"][key]["result"], answers[key]["result"])

    def test_mixed_and_paused_requests(self):
        settings = load_pinned_settings(MIXED)
        for name, subset, delay, passing, changed in [
            ("mixed", [], 0, [*SHORT, "long-action"], 15),
            ("idle-1", SHORT, 1, ["refund", "card-route"], 10),
            ("idle-10", SHORT, 10, ["refund"], 10),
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
