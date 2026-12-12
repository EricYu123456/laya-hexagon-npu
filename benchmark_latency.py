"""Measure complete Laya predictions on the same board using both backends."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import tempfile
import time

from benchmark_fidelity import (
    ROOT, accelerator_stats, below_one_percent, candidate_assets, decision_metrics, json_hash, load_agent,
    model_fingerprint, percentile, runtime_info, sha256_file, summarize_decisions, token_metadata,
)
from benchmark_probes import expected_bucket_calls, validate_suite


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_settings(assets, counters):
    """Identify a fully resident deployment independently of its bundle paths."""
    buckets = assets["supported_buckets"]
    routes = assets.get("routing_buckets", buckets)
    if (routes != counters.get("routing_buckets", buckets) or not routes or not buckets
            or routes != sorted(set(routes)) or not set(routes).issubset(buckets) or routes[-1] != max(buckets)):
        raise ValueError("Inconsistent routing buckets in pinned NPU report")
    if assets.get("sustained", False) is not counters.get("sustained", False):
        raise ValueError("Inconsistent sustained setting in pinned NPU report")
    if ("arm_head_sha256" in assets) != ("arm_head" in counters):
        raise ValueError("Inconsistent Arm head setting in pinned NPU report")
    groups = [{k: g[k] for k in ("buckets", "build_sha256", "verification_sha256")}
              for g in assets.get("shared_contexts", [])]
    if (not buckets or sorted(b for g in groups for b in g["buckets"]) != sorted(buckets)
            or counters["session_creations"] != len(buckets) or counters["session_evictions"] != 0
            or counters["resident_session_limit"] < len(buckets)):
        raise ValueError("Expected every bucket to be pinned at startup with no evictions")
    return {
        "manifest_canonical_sha256": assets["manifest_canonical_sha256"],
        "checkpoint_sha256": assets["checkpoint_sha256"],
        "models": {str(b): assets["models"][str(b)]["sha256"] for b in buckets},
        "shared_contexts": groups,
        **({"routing_buckets": routes} if routes != buckets else {}),
        "resident_session_limit": counters["resident_session_limit"],
        **({"sustained": True} if assets.get("sustained") else {}),
        **({"arm_head_sha256": assets["arm_head_sha256"]} if "arm_head_sha256" in assets else {}),
        **{flag: assets.get(flag, False) for flag in ("mapped_checkpoint", "selected_head", "per_question")},
    }


def check_pinned_settings(assets, counters, expected):
    actual = pinned_settings(assets, counters)
    differences = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if differences:
        raise ValueError("Pinned NPU configuration differs from reference: " + ", ".join(differences))


def load_pinned_settings(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        npu = json.load(stream)["measurements"]["npu"]
    return pinned_settings(npu["assets"], npu["counters"])


def load_plan(path, selection):
    cases = []
    for item in read_json(path):
        data = read_json(path.parent / item["file"])
        case = data[item["index"]] if "index" in item else data
        questions = case["questions"]
        if "questions" in item:
            questions = {k: questions[k] for k in item["questions"]}
        cases.append({"id": item["id"], "state": case["state"], "questions": questions})
    validate_suite(cases)
    if selection:
        ids = {case["id"] for case in cases}
        if set(selection) - ids or len(selection) != len(set(selection)):
            raise ValueError("Unknown or duplicate case in --cases")
        cases = [case for case in cases if case["id"] in selection]
    return cases


def temperatures():
    values = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
            if name.startswith(("cpu", "nspss")):
                values[name] = int((zone / "temp").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return values


def timing_breakdown(before, after, elapsed_ms):
    """Return disjoint spans. Session creation time is already part of selection."""
    if "encoder_timing_ns" not in after:
        return {}
    timings = {k: (v - before["encoder_timing_ns"][k]) / 1e6
               for k, v in after["encoder_timing_ns"].items()}
    timings["other"] = elapsed_ms - sum(timings.values())
    if any(v < 0 for v in timings.values()):
        raise ValueError("Inconsistent encoder timings")
    return timings


def transition_cycle(cases, repetition=0):
    """Visit each ordered pair once, starting after a warmup ending in cases[-1]."""
    # Traverse the complete directed graph, including self-loops. Shuffle
    # outgoing edges separately each round, identically in both processes.
    rng = random.Random(repetition)
    edges = [list(range(len(cases))) for _ in cases]
    for destinations in edges:
        rng.shuffle(destinations)
    stack = [len(cases) - 1]
    reverse_path = []
    while stack:
        destinations = edges[stack[-1]]
        if destinations:
            stack.append(destinations.pop())
        else:
            reverse_path.append(stack.pop())
    reverse_path.pop()  # The previous round or warmup already supplied the source.
    for index in reversed(reverse_path):
        yield cases[index]


def transition_buckets(warmup):
    """An unambiguous graph transition needs one distinct bucket per case."""
    buckets = {}
    for item in warmup:
        if len(item["bucket_calls"]) != 1:
            raise ValueError("Each transition case must use exactly one NPU bucket")
        buckets[item["case"]] = int(next(iter(item["bucket_calls"])))
    if len(buckets) < 2 or len(set(buckets.values())) != len(buckets):
        raise ValueError("Use at least two transition cases with distinct NPU buckets")
    return buckets


def transition_summary(npu, repeats):
    """Compare each timed transition to repeating the identical destination request."""
    order = npu["order"]
    warmup = [item for item in order if item["warmup"]]
    buckets = transition_buckets(warmup)
    groups = {(a, b): [] for a in buckets for b in buckets}
    previous = warmup[-1]["case"]
    for item in order[len(warmup):]:
        current = item["case"]
        if item["warmup"] or set(item["bucket_calls"]) != {str(buckets[current])}:
            raise ValueError("Inconsistent graph transition after warmup")
        groups[previous, current].append(item)
        previous = current
    if any(len(samples) != repeats for samples in groups.values()):
        raise ValueError("Incomplete graph transition coverage")
    rows = []
    for (source, target), samples in groups.items():
        same = groups[target, target]
        elapsed = statistics.median(s["elapsed_ms"] for s in samples)
        rows.append({
            "from_case": source, "to_case": target,
            "from_bucket": buckets[source], "to_bucket": buckets[target],
            "samples": len(samples),
            "session_loads": sum(s["session_loads"] for s in samples),
            "selection_median_ms": statistics.median(s["timing_ms"]["selection"] for s in samples),
            "run_median_ms": statistics.median(s["timing_ms"]["run"] for s in samples),
            "predict_median_ms": elapsed,
            "delta_vs_same_bucket_ms": elapsed - statistics.median(s["elapsed_ms"] for s in same),
        })
    return rows


class EncoderTrace:
    """Time the outer boundaries of an encoder call without retaining model inputs."""

    def __init__(self, encoder):
        self.hooks = [encoder.register_forward_pre_hook(self._enter), encoder.register_forward_hook(self._leave)]
        self.reset()

    def reset(self):
        self.first = self.last = None
        self.entries = self.exits = 0

    def _enter(self, module, inputs):
        if self.first is None:
            self.first = time.perf_counter_ns()
        self.entries += 1

    def _leave(self, module, inputs, output):
        self.last = time.perf_counter_ns()
        self.exits += 1

    def finish(self, begin, end, initial, final):
        if (not self.entries or self.exits != self.entries
                or not begin <= self.first <= self.last <= end):
            raise ValueError("Missing or inconsistent encoder hooks during prediction")
        return {
            "encoder_calls": self.entries,
            "cpu_split_ms": {"before_encoder": (self.first - begin) / 1e6,
                             "after_encoder": (end - self.last) / 1e6},
            "page_faults": {"minor": final.ru_minflt - initial.ru_minflt,
                            "major": final.ru_majflt - initial.ru_majflt},
        }

    def close(self):
        for hook in self.hooks:
            hook.remove()


def worker(args, cases, backend, output):
    import resource
    import torch
    initial_temps = temperatures()
    started = time.perf_counter()
    args.backend = backend
    args.module = args.npu_module if backend == "npu" else None
    torch.set_num_interop_threads(1)
    agent, module = load_agent(args)
    load_seconds = time.perf_counter() - started
    records = {case["id"]: {"samples_ms": []} for case in cases}
    order = []
    assets = agent.fidelity_metadata() if backend == "npu" else {}
    buckets = assets.get("routing_buckets", assets.get("supported_buckets", []))
    if backend == "npu" and args.expect_pinned:
        check_pinned_settings(assets, accelerator_stats(agent), args.expect_pinned)
    trace = EncoderTrace(agent.model.encoder) if args.trace_encoder else None

    def predict(case, warmup):
        state, questions = case["state"], case["questions"]
        row = records[case["id"]]
        before = accelerator_stats(agent)
        pause = args.idle_seconds if not warmup else 0
        if pause:
            time.sleep(pause)
        if trace:
            trace.reset()
            initial = resource.getrusage(resource.RUSAGE_SELF)
        begin = time.perf_counter_ns()
        result = agent.predict(state, questions)
        end = time.perf_counter_ns()
        elapsed_ms = (end - begin) / 1e6
        if trace:
            details = trace.finish(begin, end, initial, resource.getrusage(resource.RUSAGE_SELF))
        if "result" not in row:
            row["first_predict_ms"] = elapsed_ms
            row["result"] = result
            row["tokens"] = token_metadata(agent, module, state, questions, reference=backend == "cpu")
        elif row["result"] != result:
            raise ValueError(f"Repeated inference changed output for {case['id']}")
        if result["usage"]["input_tokens"] != sum(rec["tokens"] for rec in row["tokens"].values()):
            raise ValueError(f"Reported token count differs for {case['id']}")
        item = {"case": case["id"], "warmup": warmup, "elapsed_ms": elapsed_ms, "idle_seconds": pause}
        if trace:
            item.update(details)
        if backend == "npu":
            after = accelerator_stats(agent)
            bucket_counts = {k: v - before["bucket_calls"].get(k, 0)
                             for k, v in after["bucket_calls"].items() if v != before["bucket_calls"].get(k, 0)}
            if (bucket_counts != expected_bucket_calls(row["tokens"], buckets, per_question=assets.get("per_question", False))
                    or after["npu_calls"] - before["npu_calls"] != len(questions) or after["cpu_fallbacks"]):
                raise ValueError(f"Strict encoder execution not verified for {case['id']}")
            item.update(bucket_calls=bucket_counts, session_loads=after["session_creations"] - before["session_creations"])
            if "encoder_timing_ns" in after:
                item["timing_ms"] = timing_breakdown(before, after, elapsed_ms)
            if "session_load_ns" in after:
                item["session_load_ms"] = (after["session_load_ns"] - before["session_load_ns"]) / 1e6
        if not warmup:
            row["samples_ms"].append(elapsed_ms)
        order.append(item)

    if args.pattern == "steady":
        for case in cases:
            predict(case, warmup=True)
            for _ in range(args.repeats):
                predict(case, warmup=False)
            print(f"{backend} {case['id']} median {statistics.median(records[case['id']]['samples_ms']):.1f} ms", flush=True)
    else:
        for case in cases:
            predict(case, warmup=True)
        if args.pattern == "transitions" and backend == "npu":
            transition_buckets(order)
            if any("timing_ms" not in item for item in order):
                raise ValueError("Transition measurements require encoder stage timing")
        for repetition in range(args.repeats):
            sequence = transition_cycle(cases, repetition) if args.pattern == "transitions" else cases
            for case in sequence:
                predict(case, warmup=False)
    if trace:
        trace.close()
    report = {"load_seconds": load_seconds, "records": records, "order": order, "runtime": runtime_info(),
              "module": module.__name__, "module_sha256": sha256_file(module.__file__),
              "model_files": model_fingerprint(args.model_dir),
              "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "temperature_celsius_before": initial_temps, "temperature_celsius_after": temperatures(),
              "cpu_affinity": sorted(os.sched_getaffinity(0))}
    if backend == "npu":
        report.update(assets=candidate_assets(agent), counters=accelerator_stats(agent))
        if args.expect_pinned:
            check_pinned_settings(report["assets"], report["counters"], args.expect_pinned)
    output.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def compare(cases, cpu, npu):
    if cpu["model_files"] != npu["model_files"] or cpu["runtime"] != npu["runtime"]:
        raise ValueError("CPU and NPU workers measured different checkpoints or runtimes")
    rows = []
    for case in cases:
        ref, cand = [run["records"][case["id"]] for run in (cpu, npu)]
        if ref["tokens"] != cand["tokens"] or ref["result"]["usage"] != cand["result"]["usage"]:
            raise ValueError(f"CPU and NPU inputs differ for {case['id']}")
        errors = {qid: decision_metrics(q, ref["result"]["answers"][qid], cand["result"]["answers"][qid])
                  for qid, q in case["questions"].items()}
        fidelity = summarize_decisions(list(errors.values()))
        outside = [qid for qid, error in errors.items() if error["decision_mismatch"]
                   or not below_one_percent(error["total_variation"])]
        cpu_ms, npu_ms = [statistics.median(row["samples_ms"]) for row in (ref, cand)]
        rows.append({"id": case["id"], "input_sha256": json_hash(case),
                     "question_tokens": [r["tokens"] for r in ref["tokens"].values()],
                     "cpu_median_ms": cpu_ms, "npu_median_ms": npu_ms,
                     "cpu_p90_ms": percentile(ref["samples_ms"], 0.9),
                     "npu_p90_ms": percentile(cand["samples_ms"], 0.9),
                     "speedup": cpu_ms / npu_ms, "fidelity": fidelity,
                     "questions_outside_one_percent": outside,
                     "passes_every_question_and_speed": cpu_ms / npu_ms >= 2 and not outside,
                     "passes": cpu_ms / npu_ms >= 2 and fidelity["decision_error_percent"] < 1
                               and below_one_percent(fidelity["total_variation"]["mean"])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "reports/evaluation-plans/pi-latency.json")
    parser.add_argument("--cases", nargs="+", help="Measure only these named cases from the plan")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/multilingual")
    parser.add_argument("--npu-module", help="Optional evaluation adapter (CPU always uses original Laya)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--idle-seconds", type=float, default=0,
                        help="Pause before each measured prediction on both backends, outside the timer")
    parser.add_argument("--require-no-reloads", action="store_true",
                        help="Exit nonzero if a measured request creates an NPU session after warmup")
    parser.add_argument("--expect-pinned", type=Path, metavar="REPORT",
                        help="Require the same pinned graphs, receipts and runtime flags as a prior JSON or JSON.gz run")
    parser.add_argument("--pattern", choices=["steady", "alternating", "transitions"], default="steady",
                        help="Use transitions to measure every ordered pair of fixtures, including self-pairs")
    parser.add_argument("--npu-first", action="store_true")
    parser.add_argument("--trace-encoder", action="store_true",
                        help="Measure CPU work before and after the encoder and per-prediction page faults")
    parser.add_argument("--require-targets", action="store_true", help="Exit nonzero if any selected case misses its target")
    parser.add_argument("--require-every-question", action="store_true",
                        help="Require 2x per case and matching decisions with TV below 0.01 on every question")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.idle_seconds) or args.idle_seconds < 0:
        parser.error("Use a finite nonnegative idle interval")
    if args.output.exists() or args.repeats < 1 or args.threads < 1:
        parser.error("Use a fresh output file and positive threads and repeats")
    cases = load_plan(args.plan, args.cases)
    if args.expect_pinned:
        args.expect_pinned = load_pinned_settings(args.expect_pinned)
    if args.pattern == "transitions" and len(cases) < 2:
        parser.error("Transitions require at least two cases")
    order = ["npu", "cpu"] if args.npu_first else ["cpu", "npu"]
    runs = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        for backend in order:
            file = Path(tmp) / (backend + ".json")
            proc = multiprocessing.get_context("spawn").Process(target=worker, args=(args, cases, backend, file))
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"{backend} worker exited with {proc.exitcode}")
            runs[backend] = read_json(file)
        rows = compare(cases, runs["cpu"], runs["npu"])
        loads = sum(r["session_loads"] for r in runs["npu"]["order"] if not r["warmup"])
        report = {"created_utc": datetime.now(timezone.utc).isoformat(), "pattern": args.pattern,
                  "idle_seconds": args.idle_seconds, "measured_session_loads": loads,
                  "backend_order": order, "threads": args.threads, "interop_threads": 1, "repeats": args.repeats,
                  "harness_sha256": {name: sha256_file(ROOT / name) for name in
                                      ("benchmark_latency.py", "benchmark_fidelity.py", "benchmark_probes.py")},
                  "summary": rows, "all_selected_pass": all(row["passes"] for row in rows),
                  "all_questions_and_speed_pass": all(row["passes_every_question_and_speed"] for row in rows),
                  "measurements": runs}
        if args.trace_encoder:
            report["trace_encoder"] = True
        if args.pattern == "transitions":
            report["transitions"] = transition_summary(runs["npu"], args.repeats)
        if args.expect_pinned:
            report["expected_pinned_settings_sha256"] = json_hash(args.expect_pinned)
        staged = Path(tmp) / "comparison.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(staged, args.output)
    for row in rows:
        tv = row["fidelity"]["total_variation"]
        print(f"{row['id']}: {row['speedup']:.3f}x, mean TV {100*tv['mean']:.3f}%, maximum TV {100*tv['max']:.3f}%")
    print(f"NPU session loads during measured predictions: {loads}")
    return int((args.require_no_reloads and loads > 0)
               or (args.require_targets and not report["all_selected_pass"])
               or (args.require_every_question and not report["all_questions_and_speed_pass"]))


if __name__ == "__main__":
    raise SystemExit(main())
