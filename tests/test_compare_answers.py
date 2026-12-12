"""Check the paired pass/fail counts independently of the aggregate suite gate."""
from pathlib import Path
import unittest

from reports.compare_answers import compare, records, summary


class PairedComparisonTests(unittest.TestCase):
    def test_boundary_decisions_and_swapped_failures(self):
        good = {"total_variation": 0.009, "decision_mismatch": 0}
        boundary = {"total_variation": 0.01, "decision_mismatch": 0}
        changed = {"total_variation": 0.0001, "decision_mismatch": 1}
        result = summary([(good, good), (good, boundary), (boundary, changed), (changed, good)])
        self.assertEqual((result["before"]["misses"], result["after"]["misses"]), (2, 2))
        self.assertEqual([result[k] for k in ("newly_passing", "newly_failing", "failed_both")], [1, 1, 1])

    def test_archive_pairing_and_different_tokens(self):
        archive = Path(__file__).resolve().parents[1] / "reports/pinned-2026-12-12/qualification.tar.gz"
        first, second = records(archive), records(archive)
        groups = compare(first, second)
        self.assertEqual(groups["all"]["questions"], 3263)
        self.assertEqual(groups["all"]["failed_both"], 424)
        self.assertEqual(groups["all"]["newly_passing"], 0)
        self.assertTrue(all(v["before"] == v["after"] for v in groups.values()))
        for prefix in ("type_", "tokens_"):
            self.assertEqual(sum(v["questions"] for k, v in groups.items() if k.startswith(prefix)), 3263)
        second["typed-decisions-full-npu.json"]["records"][0]["tokens"] = {}
        with self.assertRaisesRegex(ValueError, "token sequence"):
            compare(first, second)
