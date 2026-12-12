"""Compare two audited Pi runs question by question against the same native outputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_fidelity import below_one_percent, decision_metrics, percentile


def records(archive):
    """Read flat JSON evidence directly without extracting files."""
    files = {}
    with tarfile.open(archive, "r:gz") as stream:
        for entry in stream:
            if (not entry.isfile() or entry.name != Path(entry.name).name
                    or not entry.name.endswith(".json") or entry.name in files):
                raise ValueError(f"Unexpected archive entry {entry.name}")
            files[entry.name] = json.load(stream.extractfile(entry))
    return files


def paired(before, after):
    left, right = (run["qualification-plan.json"] for run in (before, after))
    for key in ("historical_inventory_sha256", "model_files", "suites"):
        if not left[key] or left[key] != right[key]:
            raise ValueError(f"Qualification plans differ on {key}")
    for entry in left["suites"]:
        for key in ("suite", "reference"):
            if before[entry[key]] != after[entry[key]]:
                raise ValueError(f"Different {key} for {entry['name']}")
        inputs = before[entry["suite"]]
        native = before[entry["reference"]]["records"]
        runs = [run[entry["candidate"]]["records"] for run in (before, after)]
        for request, ref, old, new in zip(inputs, native, *runs, strict=True):
            if (len({r["id"] for r in (request, ref, old, new)}) != 1
                    or not ref["input_sha256"] == old["input_sha256"] == new["input_sha256"]
                    or not ref["tokens"] == old["tokens"] == new["tokens"]):
                raise ValueError(f"Input or token sequence changed for {request['id']}")
            for key, question in request["questions"].items():
                original = ref["output"]["answers"][key]
                errors = [decision_metrics(question, original, run["output"]["answers"][key])
                          for run in (old, new)]
                yield ref["tokens"][key]["tokens"], question["type"], errors


def summary(pairs):
    def missed(item):
        return bool(item["decision_mismatch"]) or not below_one_percent(item["total_variation"])

    def metrics(items):
        tv = [item["total_variation"] for item in items]
        return {"mismatches": sum(item["decision_mismatch"] for item in items),
                "misses": sum(map(missed, items)), "mean_tv": statistics.mean(tv),
                "p95_tv": percentile(tv, 0.95), "max_tv": max(tv)}

    old, new = zip(*pairs, strict=True)
    return {"questions": len(pairs), "before": metrics(old), "after": metrics(new),
            "newly_passing": sum(missed(a) and not missed(b) for a, b in pairs),
            "newly_failing": sum(not missed(a) and missed(b) for a, b in pairs),
            "failed_both": sum(missed(a) and missed(b) for a, b in pairs)}


def compare(before, after):
    groups = defaultdict(list)
    for length, kind, pair in paired(before, after):
        upper = next(limit for limit in (64, 192, 384, 768, 1024) if length <= limit)
        lower = {64: 1, 192: 65, 384: 193, 768: 385, 1024: 769}[upper]
        for key in ("all", f"tokens_{lower}_{upper}", f"type_{kind}"):
            groups[key].append(pair)
    if not groups:
        raise ValueError("No paired questions")
    return {k: summary(rows) for k, rows in sorted(groups.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="First audited qualification.tar.gz")
    parser.add_argument("after", type=Path, help="Second audited qualification.tar.gz")
    args = parser.parse_args()
    print(json.dumps(compare(records(args.before), records(args.after)), indent=2, allow_nan=False))
