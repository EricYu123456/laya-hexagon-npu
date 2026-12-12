"""Exercise the offline setup check without a Qualcomm driver or graph compiler."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from npu import doctor
from npu.fidelity_runtime import sha256_file


class DoctorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.json"
        self.model = self.root / "graph.onnx"
        self.model.write_bytes(b"graph")
        checkpoint = self.root / "model.safetensors"
        checkpoint.write_bytes(b"weights")
        self.manifest.write_text(json.dumps({
            "buckets": {"64": self.model.name},
            "model_sha256": {"64": sha256_file(self.model)},
            "checkpoint_sha256": sha256_file(checkpoint),
        }))
        (self.root / "encoder").mkdir()
        (self.root / "encoder/config.json").write_text(json.dumps({
            "local_attention": 128, "pad_token_id": 0, "hidden_size": 768,
        }))
        for name in ("libQnnHtp.so", "libQnnHtpV68Stub.so", "libQnnHtpV68Skel.so"):
            (self.root / name).write_bytes(name.encode())
        self.cache = self.root / "contexts"
        self.environment = {"LAYA_NPU_CACHE_DIR": str(self.cache), "LD_LIBRARY_PATH": str(self.root),
                            "ADSP_LIBRARY_PATH": str(self.root)}

    def test_cache_path_predicted_without_registering_or_loading_a_provider(self):
        forbidden = Mock(side_effect=AssertionError("must not create an inference session"))
        modules = {"onnxruntime": SimpleNamespace(__version__="1.30.0", InferenceSession=forbidden),
                   "onnxruntime_qnn": SimpleNamespace(__version__="2.5.0",
                                                      get_qnn_htp_path=lambda: str(self.root / "libQnnHtp.so"))}
        with patch.dict(os.environ, self.environment, clear=True), patch.dict(sys.modules, modules), \
                patch.object(doctor, "versions", return_value={}), patch.object(doctor, "check_driver", return_value="ok"), \
                patch.object(doctor, "memory_info", return_value={}):
            args = ["--model-dir", str(self.root), "--manifest", str(self.manifest), "--json"]
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(doctor.main(args + ["--require-cached"]), 1)
            result = json.loads(output.getvalue())
            self.assertEqual(result["errors"], {})
            self.assertFalse(self.cache.exists())
            graph = result["checks"]["contexts"]["graphs"][0]
            self.assertEqual(graph["state"], "cache_missing")
            candidate = Path(graph["path"])
            self.assertEqual(candidate.parent, self.cache)
            self.cache.mkdir()
            candidate.write_bytes(b"existing")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(doctor.main(args + ["--require-cached"]), 0)
            candidate.write_bytes(b"")
            self.assertFalse(doctor.diagnose(self.manifest, self.root)["all_context_files_present"])
            os.environ["LAYA_NPU_CONTEXT_CACHE"] = "0"
            check = doctor.diagnose(self.manifest, self.root)
            self.assertEqual(check["checks"]["contexts"]["graphs"][0]["state"], "cache_disabled")
            self.assertEqual(candidate.read_bytes(), b"")
        forbidden.assert_not_called()

    def test_prints_active_and_skipped_lengths(self):
        plan = {"resident_limit": 2, "flags": {}, "routing_buckets": [192],
                "graphs": [{"bucket": b, "state": "verified_group", "path": "/group"} for b in (168, 192)]}
        report = {"checks": {"contexts": plan}, "warnings": [], "errors": {}, "next_step": "Ready"}
        output = io.StringIO()
        with patch.object(doctor, "diagnose", return_value=report), redirect_stdout(output):
            self.assertEqual(doctor.main([]), 0)
        self.assertIn("active graph lengths [192]", output.getvalue())
        self.assertIn("168 (skipped, still loads at startup)", output.getvalue())
        self.assertNotIn("192 (skipped, still loads at startup)", output.getvalue())

    def test_changed_graph_stops_before_cache_prediction(self):
        self.model.write_bytes(b"changed")
        with patch.object(doctor, "context_plan") as plan:
            result = doctor.diagnose(self.manifest, self.root)
        self.assertIn("models", result["errors"])
        self.assertFalse(result["all_context_files_present"])
        plan.assert_not_called()

    def test_partial_duplicate_and_incompatible_groups_fail(self):
        hashes = {64: "a", 192: "b"}
        backend = {"onnxruntime": "1", "onnxruntime_qnn": "2"}
        record = {"buckets": [64]}
        with patch("npu.shared_context.read_verified", return_value=(backend, record, backend)):
            self.assertEqual(set(doctor.pinned_buckets(hashes, backend, "short", 2, False, True)), {64})
            for setting, limit, full, enabled in (("short", 1, False, True), ("short", 2, True, True),
                                                  ("short", 2, False, False),
                                                  (os.pathsep.join(["short", "short"]), 3, False, True)):
                with self.assertRaises(ValueError):
                    doctor.pinned_buckets(hashes, backend, setting, limit, full, enabled)
            with self.assertRaisesRegex(ValueError, "QNN versions"):
                doctor.pinned_buckets(hashes, {**backend, "onnxruntime": "other"}, "short", 2, False, True)

    def test_smallest_cgroup_limit_including_parent_is_reported(self):
        proc = self.root / "proc"
        groups = self.root / "cgroup"
        (proc / "self").mkdir(parents=True)
        (proc / "meminfo").write_text("MemAvailable: 2048 kB\nSwapFree: 10 kB\n")
        (proc / "self/cgroup").write_text("0::/parent/child\n")
        (groups / "parent/child").mkdir(parents=True)
        (groups / "parent/child/memory.max").write_text("max\n")
        (groups / "parent/memory.max").write_text("1234567\n")
        self.assertEqual(doctor.memory_info(proc, groups),
                         {"MemAvailable": 2097152, "SwapFree": 10240, "cgroup_limit": 1234567})
