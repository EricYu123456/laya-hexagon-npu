"""Compare the padding and time planners with exhaustive deployment choices."""
from itertools import combinations
import unittest

from npu.fidelity_runtime import select_bucket
from npu.plan_buckets import plan


class BucketPlannerTests(unittest.TestCase):
    def test_exact_optimum_under_both_routing_policies(self):
        requests = [[51, 47], [166], [403, 379, 377, 346, 370], [1024], [192, 168]]
        options = [56, 168, 192, 352, 384, 448, 768, 1024]
        for policy in (True, False):
            for budget in range(2, len(options) + 1):
                actual = plan(requests, options, budget, keep=[768], per_question=policy)
                costs = []
                for k in range(2, budget + 1):
                    for widths in combinations(options, k):
                        if not {768, 1024}.issubset(widths):
                            continue
                        processed = sum(select_bucket(widths, n if policy else max(row))
                                        for row in requests for n in row)
                        costs.append((processed, k, widths))
                expected, _, lengths = min(costs)
                self.assertEqual(actual["buckets"], list(lengths))
                self.assertEqual(actual["processed_positions"], expected)
                self.assertEqual(actual["padding_positions"], expected - sum(map(sum, requests)))
                self.assertEqual(sum(actual["calls_by_bucket"].values()), sum(map(len, requests)))

    def test_workload_weights_and_capacity(self):
        short = [[16], [16], [16], [192]]
        self.assertEqual(plan(short, [1024, 192, 16], 2)["buckets"], [192, 1024])
        self.assertEqual(plan(short * 2 + [[16]] * 10, [1024, 192, 16], 2)["buckets"], [16, 1024])
        self.assertEqual(plan([[1]], [32, 64, 1024], 3)["calls_by_bucket"], {"32": 1, "1024": 0})
        self.assertEqual(plan([[10, 32]], [16, 32, 1024], 3)["buckets"], [32, 1024])
        result = plan([[10, 32]], [16, 32, 1024], 3, per_question=True)
        self.assertEqual(result["padding_positions"], 6)

    def test_measured_time_can_favor_extra_padding(self):
        requests = [[166], [51, 47], [403, 345], [380], [150, 10]]
        costs = {56: 90, 168: 347, 192: 292, 384: 645, 448: 830, 1024: 2050}
        for policy in (False, True):
            for budget in range(1, len(costs) + 1):
                result = plan(requests, list(costs), budget, per_question=policy, encoder_ns=costs)
                choices = []
                for k in range(1, budget + 1):
                    for widths in combinations(costs, k):
                        if 1024 not in widths:
                            continue
                        calls = [select_bucket(widths, n if policy else max(row))
                                 for row in requests for n in row]
                        choices.append((sum(costs[b] for b in calls), k, widths, sum(calls)))
                best, _, selected, processed = min(choices)
                self.assertEqual(result["estimated_encoder_ms"], best / 1e6)
                self.assertEqual(result["buckets"], list(selected))
                self.assertNotIn(168, selected)
                self.assertEqual(result["processed_positions"], processed)
        self.assertEqual(plan([[166]], list(costs), 2, keep=[168], encoder_ns=costs)["buckets"], [168, 1024])
        for invalid in ({}, {1024: True}, {1024: 1.5}, {1024: 0}, {1024: -5}, []):
            self.assertRaises(ValueError, plan, [[166]], [1024], 1, encoder_ns=invalid)

    def test_refuse_to_drop_questions_or_capacity(self):
        for data in ([], [[1], []], [[0]], [[True]], [[1.5]], [[1025]], [52]):
            with self.subTest(data=data):
                self.assertRaises(ValueError, plan, data, [64, 1024], 2)
        for options in ([], [64, 768], [1, 1024], [960, 1024]):
            self.assertRaises(ValueError, plan, [[1]], options, 2)
        self.assertRaises(ValueError, plan, [[1]], [64, 1024], 1, keep=[64])
        self.assertRaises(ValueError, plan, [[1]], [64, 1024], 2, keep=[128])
