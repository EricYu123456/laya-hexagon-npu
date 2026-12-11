import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from npu.bound_residuals import bound_ranges, transform
from npu.fidelity_runtime import sha256_file


def residual_graph(*, axis=-1, keep=1, floor=1, second_scale="maximum_b", second_input="b"):
    nodes = [
        helper.make_node("Constant", [], ["axis"], value=numpy_helper.from_array(np.array([axis], np.int64))),
        helper.make_node("Constant", [], ["floor"],
                         value=numpy_helper.from_array(np.full((1, 3, 1), floor, np.float32))),
    ]
    denominator = "floor"
    for key, value in [("a", "a"), ("b", second_input)]:
        nodes.extend([
            helper.make_node("Abs", [value], ["abs_" + key]),
            helper.make_node("ReduceMax", ["abs_" + key, "axis"], ["max_" + key], keepdims=keep),
            helper.make_node("Max", [denominator, "max_" + key], ["maximum_" + key]),
        ])
        denominator = "maximum_" + key

    def quantize(name):
        nodes.extend([
            helper.make_node("QuantizeLinear", [name, "scale", "zero"], [name + "_q"]),
            helper.make_node("DequantizeLinear", [name + "_q", "scale", "zero"], [name + "_dq"]),
        ])

    for name, divisor in [("a", "maximum_b"), ("b", second_scale)]:
        nodes.append(helper.make_node("Div", [name, divisor], ["div_" + name]))
        quantize("div_" + name)
    nodes.append(helper.make_node("Concat", ["div_a_dq", "div_b_dq"], ["joined"], axis=-1, name="/mlp_norm/Concat"))
    quantize("joined")
    quantize("a")
    graph = helper.make_graph(nodes, "bands",
                              [helper.make_tensor_value_info(k, TensorProto.FLOAT, [1, 3, 2]) for k in ("a", "b")],
                              [helper.make_tensor_value_info("joined_dq", TensorProto.FLOAT, [1, 3, 4])],
                              [numpy_helper.from_array(np.array(0.05, np.float32), "scale"),
                               numpy_helper.from_array(np.array(1, np.uint16), "zero")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


class BoundResidualsTest(unittest.TestCase):
    def test_common_range_preserves_unrelated_uses_of_shared_parameters(self):
        model = residual_graph()
        self.assertEqual(bound_ranges(model), {"joins": 1, "quantization_pairs": 3})
        onnx.checker.check_model(model)
        tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
                if node.input[0] in ("a", "a_q"):
                    self.assertEqual(node.input[1:], ["scale", "zero"])
                else:
                    self.assertEqual(tensors[node.input[1]], np.float32(1 / 32767))
                    self.assertEqual(tensors[node.input[2]], 32768)
        with self.assertRaisesRegex(ValueError, "already contains"):
            bound_ranges(model)

    def test_rejects_unexpected_reductions_and_missing_bands(self):
        for options, message in [
            ({"axis": 1}, "per-token"), ({"keep": 0}, "per-token"),
            ({"second_scale": "maximum_a"}, "share a scale"),
            ({"second_input": "a"}, "cover all bands"), ({"floor": 0.5}, "floor"),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                bound_ranges(residual_graph(**options))

    def test_rejects_ambiguous_quantization(self):
        model = residual_graph()
        model.graph.node.append(helper.make_node("QuantizeLinear", ["joined", "scale", "zero"], ["unused"]))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bound_ranges(model)

    def test_transform_binds_output_to_the_verified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "backbone_3_a16w8.onnx"
            onnx.save(residual_graph(), src)
            manifest = root / "manifest.json"
            metadata = {"buckets": {"3": src.name}, "model_sha256": {"3": sha256_file(src)}}
            manifest.write_text(json.dumps(metadata), encoding="utf-8")
            out = root / "out"
            record = transform(manifest, 3, out)
            self.assertEqual(record["source_sha256"], sha256_file(src))
            result = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(result["model_sha256"]["3"], sha256_file(out / src.name))
            with self.assertRaises(FileExistsError):
                transform(manifest, 3, out)
            src.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                transform(manifest, 3, root / "unsafe")
            self.assertFalse((root / "unsafe").exists())
