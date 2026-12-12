"""Time each directed transition between pinned encoder graphs on the Pi."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

from benchmark_fidelity import summarize_values


def read_profile(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def encoder_costs(profile):
    """Recompute median times in ns for offline planning, checking coverage and counters."""
    try:
        settings = profile["settings"]
        widths = sorted(map(int, settings["models"]))
        rounds = profile["rounds"]
        samples = profile["samples"]
        if (profile["version"] != 1 or not widths or min(widths) < 1 or len(widths) > 1024
                or len(set(widths)) != len(widths) or "routing_buckets" in settings
                or type(rounds) is not int or rounds < 1
                or not isinstance(samples, list) or len(samples) != rounds * len(widths)**2):
            raise ValueError("Expected a complete profile with no skipped graphs")
        counters = profile["counters"]
        if (counters["session_creations"] != len(widths) or counters["session_evictions"] != 0
                or counters["cpu_fallbacks"] != 0 or counters["npu_calls"] != len(samples) + len(widths)
                or counters["bucket_calls"] != {str(b): 1 + rounds * len(widths) for b in widths}):
            raise ValueError("Profile counters disagree or inference reloaded a graph")
        timings = defaultdict(list)
        previous = widths[-1]
        pairs = Counter()
        for index, row in enumerate(samples, 1):
            b, elapsed = row["to"], row["encoder_ns"]
            select, run = row["selection_ns"], row["run_ns"]
            if (any(type(v) is not int for v in (row["from"], b, elapsed, select, run))
                    or row["from"] != previous or b not in widths
                    or select < 0 or run < 1 or select + run > elapsed):
                raise ValueError("Invalid transition or timing in encoder profile")
            pairs[previous, b] += 1
            timings[b].append(elapsed)
            previous = b
            if index % (len(widths)**2) == 0:
                if previous != widths[-1] or len(pairs) != len(widths)**2:
                    raise ValueError("Incomplete transition round")
                pairs.clear()
        return {b: round(median(timings[b])) for b in widths}
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Invalid encoder profile structure") from error


def summarize(profile):
    """Separate host graph selection from the complete timed encoder calls."""
    costs = encoder_costs(profile)
    selection = {"changed": [], "repeated": []}
    by_graph = {b: {"changed": [], "repeated": []} for b in costs}
    for row in profile["samples"]:
        kind = "repeated" if row["from"] == row["to"] else "changed"
        selection[kind].append(row["selection_ns"] / 1e6)
        by_graph[row["to"]][kind].append(row["encoder_ns"] / 1e6)
    return {
        "selection_ms": {name: summarize_values(values) for name, values in selection.items()},
        "encoder_ms_by_destination": {
            str(b): {"median_ms": costs[b] / 1e6,
                     **{name: summarize_values(values) for name, values in times.items()}}
            for b, times in by_graph.items()
        },
    }


def measure(agent, rounds):
    import torch
    from benchmark_latency import pinned_settings, transition_cycle

    counters = agent.npu_stats
    settings = pinned_settings(agent.fidelity_metadata(), counters)
    if "routing_buckets" in settings or counters["npu_calls"]:
        raise ValueError("Start with a fresh agent and unset LAYA_NPU_SKIP_BUCKETS")
    widths = sorted(map(int, settings["models"]))
    encoder = agent.model.encoder
    # The same deterministic prefix fills each graph. Do not copy request text into the profile.
    inputs = {b: (torch.arange(b).remainder(251).add(4).unsqueeze(0),
                  torch.ones((1, b), dtype=torch.long)) for b in widths}
    digests = {}
    samples = []

    def predict(b, source=None):
        before = counters["encoder_timing_ns"].copy()
        calls = counters["bucket_calls"].get(str(b), 0)
        start = time.perf_counter_ns()
        hidden = encoder(*inputs[b]).last_hidden_state
        elapsed = time.perf_counter_ns() - start
        if counters["bucket_calls"].get(str(b)) != calls + 1:
            raise ValueError(f"Expected one call to the {b}-token graph")
        after = counters["encoder_timing_ns"]
        digest = hashlib.sha256(hidden.contiguous().numpy()).hexdigest()
        if source is None:
            digests[str(b)] = digest
        else:
            if digests[str(b)] != digest:
                raise ValueError(f"Encoder output changed when switching from {source} to {b}")
            samples.append({
                "from": source, "to": b, "encoder_ns": elapsed,
                "selection_ns": after["selection"] - before["selection"],
                "run_ns": after["run"] - before["run"],
            })

    with torch.no_grad():
        for width in widths:
            predict(width)
        previous = widths[-1]
        for i in range(rounds):
            for width in transition_cycle(widths, i):
                predict(width, previous)
                previous = width
    return {
        "version": 1, "rounds": rounds, "settings": settings, "samples": samples,
        "output_sha256": digests, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "threads": torch.get_num_threads(),
        "counters": {k: counters[k] for k in ("npu_calls", "cpu_fallbacks", "session_creations",
                                               "session_evictions", "bucket_calls", "session_load_ns")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/multilingual"))
    parser.add_argument("--rounds", type=int, default=1, help="One round visits every ordered pair once")
    parser.add_argument("--threads", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Run on the Pi and save the raw measurements as JSON")
    mode.add_argument("--summarize", type=Path, help="Audit a JSON or JSON.gz profile offline and print timings")
    args = parser.parse_args()
    if args.summarize:
        try:
            print(json.dumps(summarize(read_profile(args.summarize)), indent=2, allow_nan=False))
        except (ValueError, OSError, EOFError) as exc:
            parser.error(str(exc))
        return
    if args.rounds < 1 or args.threads < 1:
        parser.error("Rounds and threads must be positive")
    if args.output.exists() or args.output.suffix == ".gz":
        parser.error("Use a fresh, uncompressed output path")
    if os.environ.get("LAYA_NPU_SKIP_BUCKETS") or not os.environ.get("LAYA_NPU_SHARED_CONTEXT"):
        parser.error("Pin all graphs and unset LAYA_NPU_SKIP_BUCKETS before profiling")

    import torch
    import laya_npu
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    agent = laya_npu.load(str(args.model_dir))
    startup = time.perf_counter() - start
    data = measure(agent, args.rounds)
    data["created_utc"] = datetime.now(timezone.utc).isoformat()
    data["load_seconds"] = startup
    medians = encoder_costs(data)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Startup {startup:.2f} s. {len(data['samples'])} timed encoder calls with no reloads.")
    for b, value in medians.items():
        print(f"{b:4} tokens  {value / 1e6:8.2f} ms median")


if __name__ == "__main__":
    main()
