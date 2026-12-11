"""Derive a shorter static graph from the uncorrected October precision export.

The independent 1024 export identifies sequence axes, including when the hidden
width is also 768. Learned parameters and quantization ranges come from the
768 export. Run shape-specific HTP offset calibration before inference.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from npu.fidelity_runtime import sha256_file


SOURCE_LENGTH = 768
WITNESS_LENGTH = 1024
SOURCE_SHA256 = "845d48be4c2ee3aa5ae01134c49de1e238e7432e8cac777f69b372e3f36afcb7"
WITNESS_SHA256 = "3d340584c749245e8fe18ea71ba81002b02db482a41c44395533113ac222365c"


def shorter_dim(source, witness, length):
    if source == witness:
        return source
    if (source, witness) == (SOURCE_LENGTH, WITNESS_LENGTH):
        return length
    if (source, witness) == (SOURCE_LENGTH - 1, WITNESS_LENGTH - 1):
        return length - 1
    raise ValueError(f"Unrecognized dimension change: {source} -> {witness}")


def shorten_tensor(tensor, witness, length):
    shape = tuple(shorter_dim(a, b, length) for a, b in zip(tensor.dims, witness.dims, strict=True))
    if shape == tuple(tensor.dims):
        return False
    data = numpy_helper.to_array(tensor)
    sliced = data[tuple(slice(end) for end in shape)]
    tensor.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(sliced), name=tensor.name))
    return True


def derive(source_manifest, witness_path, length, output_dir):
    if not 2 <= length < SOURCE_LENGTH:
        raise ValueError(f"Length must be between 2 and {SOURCE_LENGTH - 1}")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    if "htp_conv_offset_correction" in manifest or set(manifest["buckets"]) != {str(SOURCE_LENGTH)}:
        raise ValueError("Expected the single uncorrected 768-token source manifest")
    source_path = source_manifest.parent / manifest["buckets"][str(SOURCE_LENGTH)]
    if (manifest["model_sha256"].get(str(SOURCE_LENGTH)) != SOURCE_SHA256
            or sha256_file(source_path) != SOURCE_SHA256 or sha256_file(witness_path) != WITNESS_SHA256):
        raise ValueError("Expected the October precision recipe's uncorrected 768 and 1024 exports")
    if output_dir.exists():
        raise FileExistsError(output_dir)

    model = onnx.load(source_path)
    witness = onnx.load(witness_path)
    # Initializer order may differ between independently quantized exports.
    by_name = {item.name: item for item in witness.graph.initializer}
    resized_initializers = [item.name for item in model.graph.initializer
                            if shorten_tensor(item, by_name[item.name], length)]
    resized_constants = []
    by_name = {item.name: item for item in witness.graph.node}
    for node in model.graph.node:
        other = by_name[node.name]
        if node == other:
            continue
        if node.op_type != "Constant" or other.op_type != "Constant":
            raise ValueError(f"Unsupported changed node: {node.name}")
        if not shorten_tensor(node.attribute[0].t, other.attribute[0].t, length):
            raise ValueError(f"Unsupported constant: {node.name}")
        resized_constants.append(node.name)
    if len(resized_initializers) != 2 or len(resized_constants) != 44:
        raise ValueError("Unexpected position tables or normalization constants")

    for field in ("input", "output", "value_info"):
        by_name = {item.name: item for item in getattr(witness.graph, field)}
        for item in getattr(model.graph, field):
            dims = item.type.tensor_type.shape.dim
            other_dims = by_name[item.name].type.tensor_type.shape.dim
            for dim, other in zip(dims, other_dims, strict=True):
                if dim != other:
                    dim.dim_value = shorter_dim(dim.dim_value, other.dim_value, length)
    onnx.checker.check_model(model)
    provenance = {"source_length": SOURCE_LENGTH, "source_sha256": SOURCE_SHA256,
                  "shape_witness_sha256": WITNESS_SHA256}
    name = f"backbone_{length}_a16w8.onnx"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "graph"
        stage.mkdir()
        onnx.save(model, stage / name)
        manifest.update(buckets={str(length): name}, model_sha256={str(length): sha256_file(stage / name)},
                        experimental_shape_derivation=provenance)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True, help="Uncorrected 1024-token ONNX export")
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = derive(args.source_manifest, args.witness, args.length, args.output_dir)
    print(json.dumps(manifest["model_sha256"]))


if __name__ == "__main__":
    main()
