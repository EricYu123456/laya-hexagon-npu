"""Choose fixed input lengths to minimize padding or estimated encoder time."""
import argparse
from collections import Counter
import json
from pathlib import Path

from npu.fidelity_runtime import select_bucket


def _lengths(values, field):
    if not isinstance(values, list) or not values or any(type(n) is not int or n < 1 for n in values):
        raise ValueError(f"{field} must be a nonempty list of positive integer lengths")
    return values


def plan(requests, candidates, max_graphs, *, per_question=False, keep=(), encoder_ns=None):
    """Minimize the sum of per-call costs while retaining full input capacity."""
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected a nonempty list of requests")
    options = sorted(set(_lengths(candidates, "candidates")))
    if options[-1] != 1024 or any(n != 1024 and not 2 <= n <= 768 for n in options):
        raise ValueError("Use candidate lengths from 2 to 768 plus the 1024 graph")
    required = set(_lengths(list(keep), "keep") if keep else []) | {1024}
    if not required.issubset(options):
        raise ValueError("All required lengths must be candidates")
    if type(max_graphs) is not int or max_graphs < len(required):
        raise ValueError("The graph budget must fit all required lengths including 1024")
    if encoder_ns is not None:
        if not isinstance(encoder_ns, dict) or any(
            type(encoder_ns.get(b)) is not int or encoder_ns[b] < 1 for b in options
        ):
            raise ValueError("Supply a positive integer encoder time in ns for every candidate")

    counts = Counter()
    tokens = 0
    for i, request in enumerate(requests):
        lengths = _lengths(request, f"request {i}")
        if max(lengths) > 1024:
            raise ValueError(f"Request {i} exceeds the 1024-token capacity")
        tokens += sum(lengths)
        if per_question:
            counts.update(lengths)
        else:
            counts[max(lengths)] += len(lengths)

    # Each graph b serves every question in (previous, b]. No transition
    # may skip a required graph. Retain only the best path for each end
    # length and graph count. A tie favors fewer graphs, then smaller lengths.
    prefix = {0: 0}
    paths = {0: {0: (0, ())}}
    last_required = 0
    for b in options:
        prefix[b] = sum(num for length, num in counts.items() if length <= b)
        best = {}
        for prev, states in paths.items():
            if prev < last_required or (prefix[b] == prefix[prev] and b not in required):
                continue
            unit = b if encoder_ns is None else encoder_ns[b]
            cost = unit * (prefix[b] - prefix[prev])
            for k, (subtotal, chosen) in states.items():
                if k < max_graphs:
                    candidate = (subtotal + cost, chosen + (b,))
                    if k + 1 not in best or candidate < best[k + 1]:
                        best[k + 1] = candidate
        paths[b] = best
        if b in required:
            last_required = b
    best_cost, _, selected = min((cost, k, path) for k, (cost, path) in paths[1024].items())
    calls = {b: 0 for b in selected}
    for length, num in counts.items():
        calls[select_bucket(selected, length)] += num
    processed = sum(b * n for b, n in calls.items())
    result = {
        "requests": len(requests), "questions": sum(counts.values()), "per_question": per_question,
        "buckets": list(selected), "calls_by_bucket": {str(b): n for b, n in calls.items()},
        "input_tokens": tokens, "processed_positions": processed, "padding_positions": processed - tokens,
    }
    if encoder_ns is not None:
        result["estimated_encoder_ms"] = best_cost / 1e6
        result["encoder_ns_by_bucket"] = {str(b): encoder_ns[b] for b in options}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", type=Path, help="JSON list of requests, e.g. [[51,47],[166],[379,403]]")
    parser.add_argument("--candidates", nargs="+", type=int, required=True)
    parser.add_argument("--max-graphs", type=int, required=True, help="Total resident slots including 1024")
    parser.add_argument("--keep", nargs="+", type=int, default=[], help="Additional required graph lengths")
    parser.add_argument("--per-question", action="store_true", help="Simulate LAYA_NPU_PER_QUESTION=1")
    parser.add_argument("--profile", type=Path, help="Use measured costs from python -m npu.profile_buckets")
    args = parser.parse_args()
    try:
        requests = json.loads(args.lengths.read_text(encoding="utf-8"))
        costs = None
        if args.profile is not None:
            from npu.profile_buckets import encoder_costs
            costs = encoder_costs(json.loads(args.profile.read_text(encoding="utf-8")))
        result = plan(requests, args.candidates, args.max_graphs, keep=args.keep,
                      per_question=args.per_question, encoder_ns=costs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
