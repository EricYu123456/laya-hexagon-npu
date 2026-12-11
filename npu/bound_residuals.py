"""Give max-scaled residual bands a shared [-1, 1] quantization range before LayerNorm."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper

from npu.fidelity_runtime import load_bucket_manifest, sha256_file


def _source(value, producers):
    node = producers.get(value)
    while node is not None and node.op_type in {"QuantizeLinear", "DequantizeLinear", "Identity"}:
        node = producers.get(node.input[0])
    return node


def _constant(node):
    if node is not None and node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
    return None


def _scaled_bands(join, producers):
    """Match cat(x_i / max(1, max(abs(x_1)), ..., max(abs(x_n))))."""
    divisions = [_source(name, producers) for name in join.input]
    if len(divisions) < 2 or any(node is None or node.op_type != "Div" for node in divisions):
        return []
    if not any(a.name == "axis" and a.i == -1 for a in join.attribute):
        raise ValueError(f"Expected a last-axis feature join at {join.name}")
    denominators = {node.input[1] for node in divisions}
    if len(denominators) != 1:
        raise ValueError(f"Residuals do not share a scale at {join.name}")
    maximum = _source(denominators.pop(), producers)
    covered = set()
    while maximum is not None and maximum.op_type == "Max" and len(maximum.input) == 2:
        reduction = _source(maximum.input[1], producers)
        if reduction is None or reduction.op_type != "ReduceMax":
            raise ValueError(f"Unexpected scale reduction at {join.name}")
        axes = _constant(producers.get(reduction.input[1])) if len(reduction.input) == 2 else None
        if not np.array_equal(axes, [-1]) or any(a.name == "keepdims" and a.i != 1 for a in reduction.attribute):
            raise ValueError(f"Expected per-token scale reduction at {join.name}")
        absolute = _source(reduction.input[0], producers)
        if absolute is None or absolute.op_type != "Abs":
            raise ValueError(f"Missing absolute value in the scale at {join.name}")
        covered.add(absolute.input[0])
        maximum = _source(maximum.input[0], producers)
    if covered != {node.input[0] for node in divisions}:
        raise ValueError(f"Residual range does not cover all bands at {join.name}")
    floor = _constant(maximum)
    if floor is None or floor.size == 0 or not np.all(floor == 1):
        raise ValueError(f"Expected a scale floor of one at {join.name}")
    return divisions


def bound_ranges(model):
    graph = model.graph
    producers = {value: node for node in graph.node for value in node.output}
    consumers = defaultdict(list)
    for node in graph.node:
        for value in node.input:
            consumers[value].append(node)
    tensors = {item.name: item for item in graph.initializer}
    targets = set()
    joins = 0
    for node in graph.node:
        if node.op_type != "Concat" or "norm" not in node.name.lower():
            continue
        bands = _scaled_bands(node, producers)
        if bands:
            targets.update(band.output[0] for band in bands)
            targets.add(node.output[0])
            joins += 1
    if not joins:
        raise ValueError("No max-scaled LayerNorm residuals found")
    for value in targets:
        pairs = [op for op in consumers[value] if op.op_type == "QuantizeLinear" and op.input[0] == value]
        if len(pairs) != 1:
            raise ValueError(f"Expected exactly one quantization pair for {value}")
    changed = 0
    for node in graph.node:
        if node.op_type != "QuantizeLinear" or node.input[0] not in targets:
            continue
        if len(node.input) != 3 or any(name not in tensors for name in node.input[1:]):
            raise ValueError(f"Missing static quantization parameters at {node.name}")
        scale, zero = [numpy_helper.to_array(tensors[name]) for name in node.input[1:]]
        if scale.shape or zero.shape or scale.dtype != np.float32 or zero.dtype != np.uint16:
            raise ValueError(f"Expected scalar FP32 and uint16 quantization parameters at {node.name}")
        followers = consumers[node.output[0]]
        if not followers or any(dq.op_type != "DequantizeLinear" or dq.input[1:] != node.input[1:]
                                for dq in followers):
            raise ValueError(f"Expected matching Q/DQ pairs at {node.name}")
        prefix = f"__bounded_norm_{changed}"
        names = [prefix + "_s", prefix + "_z"]
        if any(name in tensors or name in producers for name in names):
            raise ValueError("Graph already contains bounded quantization parameters")
        graph.initializer.extend([
            numpy_helper.from_array(np.array(1 / 32767, np.float32), name=names[0]),
            numpy_helper.from_array(np.array(32768, np.uint16), name=names[1]),
        ])
        for follower in followers:
            follower.input[1:] = names
        node.input[1:] = names
        changed += 1
    return {"joins": joins, "quantization_pairs": changed}


def transform(source_manifest, length, output_dir):
    paths, metadata = load_bucket_manifest(source_manifest)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if set(paths) != {length} or "htp_conv_offset_correction" in metadata:
        raise ValueError("Use a single uncorrected bucket before hardware calibration")
    source = paths[length]
    digest = sha256_file(source)
    if metadata.get("model_sha256", {}).get(str(length)) != digest:
        raise ValueError("Unverified source graph")
    model = onnx.load(source)
    counts = bound_ranges(model)
    onnx.checker.check_model(model)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "bounded"
        stage.mkdir()
        target = stage / source.name
        onnx.save(model, target)
        metadata["buckets"] = {str(length): target.name}
        output_digest = sha256_file(target)
        metadata["model_sha256"] = {str(length): output_digest}
        metadata["bounded_divided_residuals"] = {
            "operation": "symmetric-bounded-divided-residual", "floor": 1.0, "scope": "both",
            "implementation_sha256": sha256_file(__file__),
        }
        record = {"source_sha256": digest, "output_sha256": output_digest, **counts}
        (stage / "range-report.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--length", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(transform(args.source_manifest, args.length, args.output_dir)))


if __name__ == "__main__":
    main()
