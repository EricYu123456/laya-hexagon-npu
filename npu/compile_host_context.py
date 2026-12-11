"""Compile one QCS6490 HTP context on Linux x86-64 and verify it against a Pi build."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

if __package__:
    from .fidelity_runtime import artifact_metadata, attention_masks, load_bucket_manifest, qnn_backend_identity, sha256_file
else:
    from fidelity_runtime import artifact_metadata, attention_masks, load_bucket_manifest, qnn_backend_identity, sha256_file

TARGET = {"htp_arch": "68", "soc_model": "35", "vtcm_mb": "2"}


def read_bound_context(bundle, graph_digest, ort_version, qnn_version):
    """Check a host context against the intended graph and the installed Pi runtime."""
    context = bundle / "context.onnx"
    report = json.loads((bundle / "build.json").read_text(encoding="utf-8"))
    if (report.get("format") != 1 or report.get("target") != TARGET or report.get("graph_sha256") != graph_digest
            or report.get("context_sha256") != sha256_file(context)):
        raise ValueError("Host context, source graph, or target binding differs from build.json")
    if (report.get("onnxruntime"), report.get("onnxruntime_qnn")) != (ort_version, qnn_version):
        raise ValueError("Use matching ORT and QNN plugin versions on the host and board")
    return context, report


def build(graph, output, optimization):
    from laya_npu import _qnn_runtime

    if output.exists():
        raise FileExistsError(output)
    graph = graph.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    ort, qnn = _qnn_runtime()
    devices = [device for device in ort.get_ep_devices() if device.ep_name == "QNNExecutionProvider"]
    if not devices:
        raise RuntimeError("Install the Linux x86-64 QNN execution provider in the host environment")
    backend = qnn.get_qnn_htp_path()
    provider = {**TARGET, "backend_path": backend, "htp_performance_mode": "burst",
                "htp_graph_finalization_optimization_mode": optimization}
    graph_hash = sha256_file(graph)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "bundle"
        stage.mkdir()
        context = stage / "context.onnx"
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_embed_mode", "1")
        options.add_session_config_entry("ep.context_file_path", str(context.resolve()))
        options.add_provider_for_devices(devices, provider)
        started = time.perf_counter()
        session = ort.InferenceSession(str(graph), sess_options=options)
        session.disable_fallback()
        dimensions = {item.name: item.shape for item in session.get_inputs()}
        del session
        if not context.is_file() or context.stat().st_size == 0 or sha256_file(graph) != graph_hash:
            raise RuntimeError("Context generation failed or the input graph changed during compilation")
        report = {"format": 1, "graph_sha256": graph_hash, "context_sha256": sha256_file(context),
                  "inputs": dimensions, "target": TARGET, "optimization_mode": optimization,
                  "build_seconds": time.perf_counter() - started, "onnxruntime": ort.__version__,
                  "onnxruntime_qnn": importlib.metadata.version("onnxruntime-qnn"),
                  "host_backend_sha256": sha256_file(backend)}
        (stage / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return report


def probe_lengths(bucket):
    return sorted({1, max(1, bucket * 2 // 3), bucket})


def probe_inputs(bucket, hidden, radius, penalty):
    # Integer draws and power-of-two scaling give identical float inputs on ARM and x86.
    for length in probe_lengths(bucket):
        rng = np.random.Generator(np.random.PCG64(371 + length))
        embeds = rng.integers(-256, 257, size=(1, bucket, hidden), dtype=np.int16).astype(np.float32) / 1024
        embeds[:, length:] = 0
        global_mask, local_mask = attention_masks(bucket, length, radius, penalty)
        yield length, {"inputs_embeds": embeds, "attn_mask": global_mask, "sliding_mask": local_mask}


def output_hashes(session, bucket, adapter):
    results = {}
    for length, feed in probe_inputs(bucket, adapter.hidden_size, adapter.local_radius, adapter.mask_penalty):
        output, = session.run(None, feed)
        if output.shape != (1, bucket, adapter.hidden_size) or output.dtype != np.float32 or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid encoder output for {length} tokens")
        results[str(length)] = hashlib.sha256(output.tobytes(order="C")).hexdigest()
    return results


def publish_verified(staged, digest, target):
    """Publish a private staged copy on the same filesystem after verification."""
    if sha256_file(staged) != digest:
        raise ValueError("Host context changed during verification")
    os.chmod(staged, 0o600)
    with staged.open("r+b") as stream:
        os.fsync(stream.fileno())
    try:
        os.link(staged, target)
    except FileExistsError:
        if sha256_file(target) != digest:
            raise FileExistsError(f"A different context already occupies {target}") from None


def verify(manifest_path, model_dir, bucket, bundle, native_cache, install_cache):
    from laya_npu import QNNEncoder, _qnn_runtime
    from npu.compile_contexts import _config_only_encoder

    if native_cache.resolve() == install_cache.resolve():
        raise ValueError("Use separate native and verified host cache directories")
    paths, manifest = load_bucket_manifest(manifest_path)
    if bucket not in paths:
        raise ValueError(f"Bucket {bucket} is absent from the deployment manifest")
    artifacts = artifact_metadata(manifest_path, manifest, paths, model_dir / "model.safetensors")
    hashes = {int(key): record["sha256"] for key, record in artifacts["models"].items()}
    ort, qnn = _qnn_runtime()
    context, report = read_bound_context(bundle, hashes[bucket], ort.__version__, importlib.metadata.version("onnxruntime-qnn"))
    adapter_args = {"model_hashes": hashes, "cache_enabled": True,
                    "zero_pad_embeddings": manifest.get("zero_pad_embeddings", False),
                    "correction_metadata": manifest.get("htp_conv_offset_correction")}
    encoder = _config_only_encoder(model_dir)
    adapter = QNNEncoder(encoder, paths, manifest.get("mask_penalty", -100), cache_dir=native_cache, **adapter_args)
    native = adapter._get_session(bucket)
    expected = output_hashes(native, bucket, adapter)
    cache_name = Path(adapter.stats["context_cache_paths"][str(bucket)]).name
    identity = qnn_backend_identity(adapter.stats["backend_fingerprint"])
    del native, adapter
    gc.collect()

    # Stage a normal service cache entry under the real runtime's computed key.
    # Loading through QNNEncoder checks the same correction backend and input signature.
    install_cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=install_cache) as directory:
        stage = Path(directory)
        cached = stage / cache_name
        shutil.copyfile(context, cached)
        if sha256_file(cached) != report["context_sha256"]:
            raise ValueError("Host context changed before loading")
        adapter = QNNEncoder(encoder, paths, manifest.get("mask_penalty", -100), cache_dir=stage, **adapter_args)
        actual = output_hashes(adapter._get_session(bucket), bucket, adapter)
        if adapter.stats["context_cache_hits"] != 1 or actual != expected:
            raise ValueError("Host context did not match the native context on all encoder probes")
        del adapter
        gc.collect()
        destination = install_cache / cache_name
        publish_verified(cached, report["context_sha256"], destination)
    return {"bucket": bucket, "graph_sha256": hashes[bucket], "context_sha256": report["context_sha256"],
            "backend": identity, "encoder_output_sha256_by_length": actual, "cache_path": str(destination.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    host = sub.add_parser("build", help="Compile an embedded context on the Linux host")
    host.add_argument("--graph", type=Path, required=True)
    host.add_argument("--output-dir", type=Path, required=True)
    host.add_argument("--optimization", choices=["0", "1", "2", "3"], default="0")
    pi = sub.add_parser("verify-install", help="Compare to a native Pi context and publish to a separate cache")
    pi.add_argument("--manifest", type=Path, required=True)
    pi.add_argument("--model-dir", type=Path, required=True)
    pi.add_argument("--bucket", type=int, required=True)
    pi.add_argument("--bundle", type=Path, required=True)
    pi.add_argument("--native-cache", type=Path, required=True)
    pi.add_argument("--install-cache", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        report = build(args.graph, args.output_dir, args.optimization)
    else:
        report = verify(args.manifest, args.model_dir, args.bucket, args.bundle, args.native_cache, args.install_cache)
    print(json.dumps(report, allow_nan=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
