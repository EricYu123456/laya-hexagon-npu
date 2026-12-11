import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from npu.compile_host_context import output_hashes, probe_inputs, publish_verified


class HostContextTests(unittest.TestCase):
    def test_probe_inputs_cover_padding_and_are_reproducible(self):
        samples = list(probe_inputs(6, 3, 1, -100))
        self.assertEqual([length for length, _ in samples], [1, 4, 6])
        for (length, feed), (_, repeated) in zip(samples, probe_inputs(6, 3, 1, -100)):
            self.assertEqual(feed["inputs_embeds"].dtype, np.float32)
            self.assertTrue(np.array_equal(feed["inputs_embeds"], repeated["inputs_embeds"]))
            self.assertTrue(np.all(feed["inputs_embeds"][:, length:] == 0))
            self.assertTrue(np.all(feed["attn_mask"][:, :, :, length:] == -100))

    def test_invalid_probe_result_cannot_qualify(self):
        from types import SimpleNamespace
        adapter = SimpleNamespace(hidden_size=3, local_radius=1, mask_penalty=-100)
        bad_session = SimpleNamespace(run=lambda names, feed: [np.full((1, 6, 3), np.nan, np.float32)])
        with self.assertRaisesRegex(RuntimeError, "Invalid encoder output"):
            output_hashes(bad_session, 6, adapter)

    def test_publication_is_idempotent_and_never_replaces_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged, target = root / "staged", root / "cache-entry"
            staged.write_bytes(b"verified")
            digest = hashlib.sha256(b"verified").hexdigest()
            with self.assertRaisesRegex(ValueError, "changed"):
                publish_verified(staged, "0" * 64, target)
            self.assertFalse(target.exists())
            publish_verified(staged, digest, target)
            publish_verified(staged, digest, target)
            other = root / "other"
            other.write_bytes(b"different")
            with self.assertRaises(FileExistsError):
                publish_verified(other, hashlib.sha256(b"different").hexdigest(), target)
            self.assertEqual(target.read_bytes(), b"verified")
