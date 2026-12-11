import copy
from pathlib import Path
import unittest

from benchmark_latency import compare, load_plan, timing_breakdown


class LatencyTests(unittest.TestCase):
    def test_frozen_fixtures_include_nested_and_multiquestion_inputs(self):
        plan = Path(__file__).resolve().parents[1] / "reports/evaluation-plans/pi-latency.json"
        cases = load_plan(plan, ["refund", "long-action"])
        self.assertEqual([c["id"] for c in cases], ["refund", "long-action"])
        self.assertEqual(len(cases[0]["questions"]), 2)
        self.assertEqual(list(cases[1]["questions"]), ["action"])
        with self.assertRaises(ValueError):
            load_plan(plan, ["missing"])
        short_cases = load_plan(plan.with_name("pi-latency-short.json"), [])
        self.assertEqual(len(short_cases), 4)
        self.assertEqual(len(short_cases[-1]["questions"]["next"]["criteria"]), 1)
        full_cycle = load_plan(plan.with_name("pi-latency-all.json"), [])
        self.assertEqual(len(full_cycle), 7)
        self.assertEqual(list(full_cycle[2]["questions"]), ["route"])

    def test_timing_breakdown_excludes_duplicate_session_load_time(self):
        before = {"encoder_timing_ns": {"selection": 1000, "input": 0, "run": 0, "output": 0}}
        after = {"encoder_timing_ns": {"selection": 501000, "input": 250000, "run": 1000000, "output": 250000},
                 "session_load_ns": 450000}
        self.assertEqual(timing_breakdown(before, after, 3),
                         {"selection": .5, "input": .25, "run": 1., "output": .25, "other": 1.})
        self.assertEqual(timing_breakdown({}, {}, 0), {})
        with self.assertRaisesRegex(ValueError, "timings"):
            timing_breakdown(before, after, 1)

    def test_ratio_uses_medians_and_fidelity_gate_is_strict(self):
        q = {"type": "noul", "instructions": "Is it ready?"}
        sample = {"id": "single", "state": "ready", "questions": {"ok": q}}
        answer = {"type": "noul", "noul": .5, "confidence": .5, "action": {"act_probability": 1}}
        row = {"samples_ms": [200, 300, 1000], "tokens": {"ok": {"tokens": 10}},
               "result": {"answers": {"ok": answer}, "usage": {"input_tokens": 10}}}
        cpu = {"records": {"single": row}, "model_files": {}, "runtime": {}}
        npu = copy.deepcopy(cpu)
        npu["records"]["single"]["samples_ms"] = [30, 150, 2000]
        result = compare([sample], cpu, npu)[0]
        self.assertEqual(result["speedup"], 2)
        self.assertTrue(result["passes"])
        npu["records"]["single"]["result"]["answers"]["ok"]["noul"] = .51
        self.assertFalse(compare([sample], cpu, npu)[0]["passes"])
        npu["records"]["single"]["tokens"]["ok"]["tokens"] = 9
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            compare([sample], cpu, npu)

    def test_single_question_at_one_percent_is_visible_in_a_passing_case(self):
        questions = {key: {"type": "noul", "instructions": key} for key in ("one", "two")}
        sample = {"id": "mixed", "state": "ready", "questions": questions}
        answer = {"type": "noul", "noul": .2, "confidence": .8, "action": {"act_probability": 1}}
        row = {"samples_ms": [100], "tokens": {key: {"tokens": 8} for key in questions},
               "result": {"answers": {key: dict(answer) for key in questions}, "usage": {"input_tokens": 16}}}
        cpu = {"records": {"mixed": row}, "model_files": {}, "runtime": {}}
        npu = copy.deepcopy(cpu)
        npu["records"]["mixed"]["samples_ms"] = [50]
        npu["records"]["mixed"]["result"]["answers"]["one"]["noul"] = .21
        result = compare([sample], cpu, npu)[0]
        self.assertTrue(result["passes"])
        self.assertFalse(result["passes_every_question_and_speed"])
        self.assertEqual(result["questions_outside_one_percent"], ["one"])
