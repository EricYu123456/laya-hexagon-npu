"""Portable packing, routing and qualification checks for the optional CPU head."""
from copy import deepcopy
import os
from unittest import mock
import unittest

import torch
from torch.nn import functional as F

from laya_npu import NPUAgent
from npu import arm_head
from qualify_one_percent import check_routing, qualification_sources


class ArmHeadTests(unittest.TestCase):
    @unittest.skipUnless(arm_head.LIBRARY.is_file() and arm_head.platform.machine() == "aarch64",
                         "requires the locally built AArch64 kernel")
    def test_native_panels_and_partial_tiles(self):
        kernel = arm_head.load_kernel()
        with torch.random.fork_rng(), torch.inference_mode():
            torch.manual_seed(931)
            for rows, cols, inner in [(1, 32, 128), (7, 160, 256), (24, 256, 768),
                                      (25, 384, 3072), (49, 2304, 768)]:
                src = torch.randn(1, rows, inner) * 0.5
                weight = torch.randn(cols, inner) / (inner ** 0.5)
                bias = torch.randn(cols) * 0.1
                actual = arm_head.Projection(weight, bias, kernel)(src)
                expected = F.linear(src, weight, bias)
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(float(torch.norm(expected - actual) / torch.norm(expected)), 0.004)

    def test_weight_panel_order_and_bias_once_per_output(self):
        w = torch.linspace(-2, 3, 160 * 256).reshape(160, 256)
        b = torch.arange(160, dtype=torch.float32)
        kernel = mock.Mock(return_value=-1)
        p = arm_head.Projection(w, b, kernel)
        self.assertEqual(tuple(p.packed.shape), (2, 5, 129, 32))
        self.assertTrue(p.packed.is_contiguous())
        self.assertTrue(torch.equal(p.packed[0, :, 0, :].reshape(-1), b.half()))
        self.assertEqual(p.packed[1, :, 0, :].count_nonzero(), 0)
        restored = p.packed[:, :, 1:, :].permute(1, 3, 0, 2).reshape(w.shape)
        self.assertTrue(torch.equal(restored, w.half()))
        with self.assertRaises(ValueError):
            p(torch.ones(2, 3, 128))
        kernel.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            p(torch.ones(2, 3, 256))
        self.assertEqual(kernel.call_args.args[:3], (6, 160, 256))

    def test_require_valid_cpu_weights_and_compatible_hardware(self):
        w = torch.ones(32, 128)
        b = torch.zeros(32)
        for weight, bias in [(w[:, :-1], b), (w[:-1], b), (w.half(), b), (w, None),
                             (w, b[:-1]), (w * 1e6, b)]:
            with self.assertRaises(ValueError):
                arm_head.Projection(weight, bias, None)
        with mock.patch.object(arm_head.platform, "machine", return_value="x86_64"):
            self.assertRaisesRegex(RuntimeError, "AArch64", arm_head.load_kernel)
        with mock.patch.dict(os.environ, {"LAYA_NPU_ARM_HEAD": "1", "LAYA_NPU_SELECTED_HEAD": "0"}):
            self.assertRaisesRegex(ValueError, "SELECTED_HEAD", NPUAgent)

    def test_first_layer_keeps_padding_semantics_and_gradient_path(self):
        def projection(weight, bias, kernel):
            return lambda hidden: F.linear(hidden, weight, bias)

        with torch.random.fork_rng():
            torch.manual_seed(64)
            layer = torch.nn.TransformerEncoderLayer(128, 2, 512, batch_first=True, norm_first=True).eval()
            reference = deepcopy(layer)
            hidden = torch.randn(2, 29, 128)
            mask = torch.zeros(2, 29, dtype=torch.bool)
            mask[1, 24:] = True
            with mock.patch.object(arm_head, "Projection", side_effect=projection):
                stats = arm_head.install_first_layer(layer, None)
            with torch.inference_mode():
                expected = reference(hidden, src_key_padding_mask=mask)
                actual = layer(hidden, src_key_padding_mask=mask)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            layer(hidden, src_key_padding_mask=mask).sum().backward()
            self.assertIsNotNone(layer.linear1.weight.grad)
            self.assertEqual(stats, {"calls": 1, "rows": 58})

    def test_qualification_freezes_the_native_library(self):
        name = "npu/liblaya_arm_projection.so"
        self.assertNotIn(name, qualification_sources(True, True, []))
        self.assertIn(name, qualification_sources(True, True, [], arm_head=True))
        plan = {"selected_head": True, "arm_head_sha256": "a" * 64,
                "harness_sha256": {name: "a" * 64}}
        check_routing(plan)
        self.assertRaises(ValueError, check_routing, dict(plan, selected_head=False))
        self.assertRaises(ValueError, check_routing, dict(plan, arm_head_sha256="b" * 64))
