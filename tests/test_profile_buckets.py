"""Validate encoder profiling independently of QNN or a model checkpoint."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_latency import transition_cycle
from npu.profile_buckets import encoder_costs, read_profile, summarize


def example():
    widths = [168, 192, 1024]
    previous = widths[-1]
    samples = []
    for i in range(2):
        for width in transition_cycle(widths, i):
            samples.append({"from": previous, "to": width, "encoder_ns": 10 * width + 2 * i,
                            "run_ns": width * 9, "selection_ns": 4})
            previous = width
    return {
        "version": 1, "rounds": 2, "samples": samples,
        "settings": {"models": {str(b): "digest" for b in widths}},
        "counters": {"session_creations": 3, "session_evictions": 0, "cpu_fallbacks": 0,
                     "npu_calls": 21, "bucket_calls": {str(b): 7 for b in widths}},
    }


class ProfileTests(unittest.TestCase):
    def test_median_excludes_warmup(self):
        self.assertEqual(encoder_costs(example()), {168: 1681, 192: 1921, 1024: 10241})

    def test_summary_compares_each_destination_with_its_own_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "measurements.json.gz"
            path.write_bytes(gzip.compress(json.dumps(example()).encode()))
            summary = summarize(read_profile(path))
        self.assertEqual(summary["selection_ms"]["changed"]["count"], 12)
        self.assertEqual(summary["selection_ms"]["repeated"]["count"], 6)
        self.assertEqual(summary["selection_ms"]["changed"]["p95"], 4e-6)
        for key, times in summary["encoder_ms_by_destination"].items():
            self.assertEqual(times["changed"]["count"], 4)
            self.assertEqual(times["repeated"]["count"], 2)
            self.assertEqual(times["median_ms"], (int(key) * 10 + 1) / 1e6)

    def test_refuse_incomplete_inconsistent_or_reloaded_profiles(self):
        source = example()
        for key in source["counters"]:
            altered = deepcopy(source)
            altered["counters"][key] = 10
            self.assertRaises(ValueError, encoder_costs, altered)
        for key, value in [("from", 192), ("to", 42), ("encoder_ns", 3), ("selection_ns", -1), ("run_ns", True)]:
            altered = deepcopy(source)
            altered["samples"][0][key] = value
            self.assertRaises(ValueError, encoder_costs, altered)
        source["samples"].pop()
        for invalid in (source, None, {}, {"version": 1}, {**example(), "rounds": True}):
            self.assertRaises(ValueError, encoder_costs, invalid)

    def test_refuse_duplicate_edges_even_with_correct_call_counts(self):
        altered = example()
        previous = 1024
        for row, width in zip(altered["samples"], [168, 192, 1024] * 6, strict=True):
            row.update({"from": previous, "to": width})
            previous = width
        self.assertRaisesRegex(ValueError, "Incomplete transition", encoder_costs, altered)
