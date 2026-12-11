import unittest

import numpy as np
from onnx import numpy_helper

from npu.derive_short_bucket import shorten_tensor, shorter_dim


class ShortBucketTests(unittest.TestCase):
    def test_sequence_axis_and_hidden_width_can_both_be_768(self):
        base = np.arange(768 * 768, dtype=np.int32).reshape(1, 768, 768)
        table = numpy_helper.from_array(base, "table")
        witness = numpy_helper.from_array(np.empty((1, 1024, 768), dtype=np.int32), "table")
        self.assertTrue(shorten_tensor(table, witness, 64))
        np.testing.assert_array_equal(numpy_helper.to_array(table), base[:, :64, :])
        self.assertEqual(table.name, "table")

    def test_norm_excludes_cls_and_unexpected_axes_fail(self):
        self.assertEqual(shorter_dim(767, 1023, 64), 63)
        self.assertEqual(shorter_dim(768, 768, 64), 768)
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            shorter_dim(768, 2048, 64)
