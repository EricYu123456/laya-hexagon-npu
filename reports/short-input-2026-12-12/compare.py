"""Compare two audited hardware runs and count individual errors against the native reference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark_fidelity import below_one_percent, decision_metrics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(deployed, candidate):
    plan = read(candidate / "qualification-plan.json")
    previous_plan = read(deployed / "qualification-plan.json")
    if (plan["historical_inventory_sha256"], plan["model_files"]) != (
            previous_plan["historical_inventory_sha256"], previous_plan["model_files"]):
        raise ValueError("The runs require the same historical inventory and native checkpoint")
    suites = {}
    all_errors = []
    total_requests = changed_outputs = npu_calls = cpu_fallbacks = 0
    buckets = Counter()
    for entry in plan["suites"]:
        previous = read(deployed / entry["candidate"])
        run = read(candidate / entry["candidate"])
        reference = read(candidate / entry["reference"])["records"]
        inputs = read(candidate / entry["suite"])
        errors = []
        changed = 0
        for case, native, old, new in zip(inputs, reference, previous["records"], run["records"], strict=True):
            if len({r["id"] for r in (case, native, old, new)}) != 1 or old["input_sha256"] != new["input_sha256"]:
                raise ValueError("Candidate and deployed requests differ")
            if not (native["tokens"] == old["tokens"] == new["tokens"]):
                raise ValueError("Native and accelerated token sequences differ")
            changed += old["output"] != new["output"]
            for key, question in case["questions"].items():
                errors.append(decision_metrics(question, native["output"]["answers"][key], new["output"]["answers"][key]))
        outside = sum(e["decision_mismatch"] or not below_one_percent(e["total_variation"]) for e in errors)
        suites[entry["name"]] = {
            "requests": len(inputs), "decisions": len(errors),
            "requests_with_different_output_from_deployed_npu": changed,
            "decision_mismatches_from_native_cpu": sum(e["decision_mismatch"] for e in errors),
            "questions_outside_one_percent": outside,
            "mean_total_variation": statistics.mean(e["total_variation"] for e in errors),
            "max_total_variation": max(e["total_variation"] for e in errors),
        }
        total_requests += len(inputs)
        changed_outputs += changed
        all_errors.extend(errors)
        counters = run["accelerator_stats_after_measurement"]
        npu_calls += counters["npu_calls"]
        cpu_fallbacks += counters["cpu_fallbacks"]
        buckets.update(counters["bucket_calls"])
    return {"requests": total_requests, "decisions": len(all_errors),
            "requests_with_different_output_from_deployed_npu": changed_outputs,
            "decision_mismatches_from_native_cpu": sum(e["decision_mismatch"] for e in all_errors),
            "questions_outside_one_percent": sum(s["questions_outside_one_percent"] for s in suites.values()),
            "mean_total_variation": statistics.mean(e["total_variation"] for e in all_errors),
            "max_total_variation": max(e["total_variation"] for e in all_errors),
            "npu_calls": npu_calls, "cpu_encoder_fallbacks": cpu_fallbacks,
            "bucket_calls": dict(sorted(buckets.items(), key=lambda item: int(item[0]))), "suites": suites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployed", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.deployed, args.candidate), indent=2, allow_nan=False))
