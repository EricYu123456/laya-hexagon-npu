"""Compare the padding planner with exhaustive deployment choices on small inputs."""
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

    def test_refuse_to_drop_questions_or_capacity(self):
        for data in ([], [[1], []], [[0]], [[True]], [[1.5]], [[1025]], [52]):
            with self.subTest(data=data):
                self.assertRaises(ValueError, plan, data, [64, 1024], 2)
        for options in ([], [64, 768], [1, 1024], [960, 1024]):
            self.assertRaises(ValueError, plan, [[1]], options, 2)
        self.assertRaises(ValueError, plan, [[1]], [64, 1024], 1, keep=[64])
        self.assertRaises(ValueError, plan, [[1]], [64, 1024], 2, keep=[128])
