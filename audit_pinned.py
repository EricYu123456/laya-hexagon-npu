"""Recompute an archived resident-graph latency comparison without a Pi or model weights."""
import argparse
from collections import Counter, defaultdict
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import median

from benchmark_fidelity import json_hash, summarize_values
from benchmark_latency import (
    check_pinned_settings, compare, load_pinned_settings, load_plan, pinned_settings,
    transition_cycle, transition_summary,
)
from benchmark_probes import expected_bucket_calls
from summarize_external import numeric_equal


def read_report(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def schedule(ids, pattern, repeats):
    if pattern == "steady":
        for key in ids:
            yield key, True
            for _ in range(repeats):
                yield key, False
    elif pattern in {"alternating", "transitions"}:
        for key in ids:
            yield key, True
        for index in range(repeats):
            for key in transition_cycle(ids, index) if pattern == "transitions" else ids:
                yield key, False
    else:
        raise ValueError("Unknown prediction order")


def check_trace(row, enabled):
    fields = {"encoder_calls", "cpu_split_ms", "page_faults"}
    if not enabled:
        if fields.intersection(row):
            raise ValueError("Encoder trace fields present without trace_encoder")
        return
    split, faults = row.get("cpu_split_ms"), row.get("page_faults")
    if (type(row.get("encoder_calls")) is not int or row["encoder_calls"] < 1
            or not isinstance(split, dict) or set(split) != {"before_encoder", "after_encoder"}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in split.values())
            or sum(split.values()) > row.get("timing_ms", {}).get("other", row["elapsed_ms"]) + 1e-6
            or not isinstance(faults, dict) or set(faults) != {"minor", "major"}
            or any(type(v) is not int or v < 0 for v in faults.values())):
        raise ValueError("Invalid encoder trace or page fault count")


def check_samples(worker, ids, pattern, repeats, idle, trace=False):
    """Reconstruct the per-case samples in execution order on each backend."""
    if set(worker["records"]) != set(ids):
        raise ValueError("Report and requested plan cover different cases")
    samples = defaultdict(list)
    for expected, row in itertools.zip_longest(schedule(ids, pattern, repeats), worker["order"]):
        if row is None or expected != (row["case"], row["warmup"]):
            raise ValueError("Missing, extra or misordered prediction")
        if row.get("idle_seconds", 0) != (0 if row["warmup"] else idle):
            raise ValueError("Inconsistent pause before prediction")
        elapsed = row["elapsed_ms"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid prediction time")
        check_trace(row, trace)
        samples[row["case"]].append(elapsed)
    for key, record in worker["records"].items():
        if samples[key] != [record["first_predict_ms"], *record["samples_ms"]]:
            raise ValueError(f"Elapsed times differ from samples for {key}")


def check_encoder(npu):
    assets, counters = npu["assets"], npu["counters"]
    if counters["cpu_fallbacks"] or counters["backend_fingerprint"]["cpu_ep_fallback"] is not False:
        raise ValueError("CPU encoder fallback detected or allowed")
    if npu["model_files"]["model.safetensors"]["sha256"] != assets["checkpoint_sha256"]:
        raise ValueError("NPU checkpoint differs from the benchmark")
    enabled = assets.get("per_question", False)
    if enabled is not counters.get("per_question", False):
        raise ValueError("Inconsistent per-question routing")
    counts = Counter()
    for row in npu["order"]:
        tokens = npu["records"][row["case"]]["tokens"]
        expected = expected_bucket_calls(tokens, assets.get("routing_buckets", assets["supported_buckets"]),
                                         per_question=enabled)
        if row["bucket_calls"] != expected:
            raise ValueError(f"Unexpected NPU graph for {row['case']}")
        counts.update(expected)
        if row["session_loads"] or row["session_load_ms"]:
            raise ValueError("NPU session loaded during a prediction")
        if "timing_ms" in row:
            parts = row["timing_ms"]
            if (set(parts) != {"selection", "input", "run", "output", "other"} or min(parts.values()) < 0
                    or not math.isclose(sum(parts.values()), row["elapsed_ms"], abs_tol=1e-6)):
                raise ValueError("Inconsistent timing breakdown")
    if dict(counts) != counters["bucket_calls"] or sum(counts.values()) != counters["npu_calls"]:
        raise ValueError("Aggregate NPU calls differ from recorded predictions")
    if "arm_head" in counters and (counters["arm_head"]["calls"] != len(npu["order"])
                                   or counters["arm_head"]["rows"] < sum(counts.values())):
        raise ValueError("Incomplete Arm decision layer execution")


def audit(data, cases, expected=None):
    """Check the recorded evidence for internal consistency against a separate input plan."""
    cpu, npu = (data["measurements"][name] for name in ("cpu", "npu"))
    if (cpu["module"] != "laya" or cpu["cpu_affinity"] != npu["cpu_affinity"]
            or sorted(data["backend_order"]) != ["cpu", "npu"]):
        raise ValueError("Expected original Laya and NPU workers with the same CPU affinity")
    settings = pinned_settings(npu["assets"], npu["counters"])
    if expected is not None:
        check_pinned_settings(npu["assets"], npu["counters"], expected)
    if ("expected_pinned_settings_sha256" in data
            and data["expected_pinned_settings_sha256"] != json_hash(settings)):
        raise ValueError("Recorded pinned settings digest differs")
    repeats, idle, pattern = data["repeats"], data.get("idle_seconds", 0), data["pattern"]
    if type(repeats) is not int or repeats < 1 or not math.isfinite(idle) or idle < 0:
        raise ValueError("Invalid repeat count or pause")
    trace = data.get("trace_encoder", False)
    if type(trace) is not bool:
        raise ValueError("Expected a boolean trace_encoder flag")
    for worker in (cpu, npu):
        check_samples(worker, [c["id"] for c in cases], pattern, repeats, idle, trace)
    check_encoder(npu)
    if data.get("measured_session_loads", 0):
        raise ValueError("Expected no measured session loads")
    if pattern == "transitions" and transition_summary(npu, repeats) != data["transitions"]:
        raise ValueError("Recorded transition matrix differs")
    rows = compare(cases, cpu, npu)
    # Python versions can round sums of probabilities differently. Use the
    # qualification comparator for floats only. All gates are recomputed.
    if (not numeric_equal(rows, data["summary"])
            or data["all_selected_pass"] is not all(row["passes"] for row in rows)
            or data["all_questions_and_speed_pass"] is not all(row["passes_every_question_and_speed"] for row in rows)):
        raise ValueError("Recorded speed or fidelity summary differs")
    return rows


def selection_times(order):
    """Only attribute a selection time to a change when both graph lengths are known."""
    previous = None
    timings = {"changed": [], "repeated": []}
    skipped = 0
    for row in order:
        calls = row["bucket_calls"]
        current = next(iter(calls)) if len(calls) == 1 else None
        if not row["warmup"]:
            if previous is None or current is None or calls[current] != 1 or "timing_ms" not in row:
                skipped += 1
            else:
                key = "repeated" if previous == current else "changed"
                timings[key].append(row["timing_ms"]["selection"])
        # Aggregate counts do not reveal the last graph of a mixed request.
        previous = current
    return {"changed_ms": summarize_values(timings["changed"]),
            "repeated_ms": summarize_values(timings["repeated"]), "unclassified_requests": skipped}


def trace_summary(report):
    """Summarize traced predictions per worker and case, excluding warmups."""
    if not report.get("trace_encoder"):
        return {}
    results = {}
    for backend, worker in report["measurements"].items():
        cases = defaultdict(list)
        for row in worker["order"]:
            if not row["warmup"]:
                cases[row["case"]].append(row)
        results[backend] = {}
        for key, rows in cases.items():
            results[backend][key] = {
                "predictions": len(rows),
                "median_before_encoder_ms": median(row["cpu_split_ms"]["before_encoder"] for row in rows),
                "median_after_encoder_ms": median(row["cpu_split_ms"]["after_encoder"] for row in rows),
                "median_encoder_ms": median(
                    row["elapsed_ms"] - sum(row["cpu_split_ms"].values()) for row in rows
                ),
                "major_faults": sum(row["page_faults"]["major"] for row in rows),
                "minor_faults": sum(row["page_faults"]["minor"] for row in rows),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON or JSON.gz produced by benchmark_latency.py")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--json", action="store_true", help="Print audited cases, startup and selection timings as JSON")
    parser.add_argument("--expect-pinned", type=Path, help="Require the same resident deployment as another report")
    parser.add_argument("--require-every-question", action="store_true",
                        help="Also fail if any case is below 2x or any answer changes decision or reaches 1% TV")
    args = parser.parse_args()
    try:
        expected = load_pinned_settings(args.expect_pinned) if args.expect_pinned else None
        report = read_report(args.report)
        rows = audit(report, load_plan(args.plan, args.cases), expected)
        npu = report["measurements"]["npu"]
        startup = npu["load_seconds"]
        if not math.isfinite(startup) or startup < 0:
            raise ValueError("Invalid NPU startup time")
        timing = selection_times(npu["order"])
    except (OSError, KeyError, TypeError, ValueError, IndexError, EOFError) as exc:
        parser.error(str(exc))
    passed = sum(r["passes_every_question_and_speed"] for r in rows)
    status = int(args.require_every_question and passed != len(rows))
    if args.json:
        payload = {"startup_seconds": startup, "session_loads_during_predictions": 0,
                   "selection": timing, "cases_passing": passed, "cases": rows}
        if report.get("trace_encoder"):
            payload["encoder_trace"] = trace_summary(report)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return status
    for row in rows:
        result = "PASS" if row["passes_every_question_and_speed"] else "MISS"
        print(f"{result}  {row['id']}  {row['speedup']:.3f}x  "
              f"max TV {100 * row['fidelity']['total_variation']['max']:.3f}%  "
              f"outside {len(row['questions_outside_one_percent'])}")
    print(f"NPU startup {startup:.2f} seconds, excluded from prediction times.")
    for key, label in (("changed_ms", "Graph changes"), ("repeated_ms", "Same graph")):
        values = timing[key]
        if values:
            print(f"{label}  n={values['count']}  median selection {values['p50']:.5f} ms  "
                  f"p95 {values['p95']:.5f} ms")
    if timing["unclassified_requests"]:
        print(f"Excluded from graph selection comparison: {timing['unclassified_requests']} timed requests")
    print(f"Consistent measurements, zero reloads. {passed}/{len(rows)} cases meet both targets.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
