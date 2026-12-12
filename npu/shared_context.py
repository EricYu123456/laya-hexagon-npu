"""Compile and qualify a group of fixed-length QNN graphs sharing one weight file."""
import argparse
import gc
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import weakref

from npu.compile_host_context import TARGET, output_hashes, probe_lengths, publish_verified, read_bound_context
from npu.fidelity_runtime import artifact_metadata, load_bucket_manifest, qnn_backend_identity, sha256_file


# The QNN plugin hands out the remaining graphs of a binary by name, process-wide.
# Consume every wrapper before another loader can request a graph with the same name.
_group_lock = threading.Lock()
_incomplete_group = False


def wrapper(bucket):
    return f"backbone_{bucket}_a16w8-ctx.onnx"


def binary(buckets):
    return Path(wrapper(min(buckets))).stem + "_qnn.bin"


def read_build(directory, hashes):
    report = json.loads((directory / "build.json").read_text(encoding="utf-8"))
    split = report.get("kind") == "split"
    target = {"htp_arch": TARGET["htp_arch"]} if split else TARGET
    if report.get("format") != 1 or report.get("target") != target:
        raise ValueError("Unsupported shared context format or HTP target")
    graphs = report.get("graph_sha256")
    if not isinstance(graphs, dict) or not graphs or (len(graphs) == 1) != split:
        raise ValueError("Expected a single split graph or a group of at least two shared graphs")
    buckets = sorted(map(int, graphs))
    for bucket in buckets:
        if bucket not in hashes or graphs.get(str(bucket)) != hashes[bucket]:
            raise ValueError(f"Shared graph differs from the deployment manifest for bucket {bucket}")
    expected = {wrapper(b) for b in buckets} | {binary(buckets)}
    if set(report["files"]) != expected:
        raise ValueError("Shared context requires exactly one binary and one wrapper per length")
    for name, digest in report["files"].items():
        file = directory / name
        if file.is_symlink() or sha256_file(file) != digest:
            raise ValueError(f"Shared context file differs from build.json: {name}")
    return report


def build(graphs, output):
    import onnx
    from laya_npu import _qnn_runtime

    if output.exists():
        raise FileExistsError(output)
    inputs = {}
    for path in graphs:
        model = onnx.load(path, load_external_data=False)
        shape = next(v for v in model.graph.input if v.name == "inputs_embeds").type.tensor_type.shape
        bucket = shape.dim[1].dim_value
        del model
        if bucket <= 0 or bucket in inputs:
            raise ValueError("Shared compilation requires distinct, static sequence lengths")
        inputs[bucket] = path.resolve()
    if len(inputs) < 2:
        raise ValueError("Supply at least two source graphs")
    hashes = {bucket: sha256_file(path) for bucket, path in inputs.items()}
    ort, qnn = _qnn_runtime()
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not devices:
        raise RuntimeError("QNN device unavailable")
    provider = {**TARGET, "backend_path": qnn.get_qnn_htp_path(), "htp_performance_mode": "burst"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp).resolve() / "group"
        stage.mkdir()
        sessions = []
        try:
            for bucket in sorted(inputs):
                options = ort.SessionOptions()
                options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                options.add_session_config_entry("ep.context_enable", "1")
                options.add_session_config_entry("ep.context_embed_mode", "0")
                options.add_session_config_entry("ep.share_ep_contexts", "1")
                if bucket == max(inputs):
                    options.add_session_config_entry("ep.stop_share_ep_contexts", "1")
                options.add_session_config_entry("ep.context_file_path", str(stage / wrapper(bucket)))
                options.add_provider_for_devices(devices, provider)
                sessions.append(ort.InferenceSession(str(inputs[bucket]), sess_options=options))
                sessions[-1].disable_fallback()
                print(f"Compiled bucket {bucket}", flush=True)
        finally:
            while sessions:
                sessions.pop()
        for bucket, path in inputs.items():
            if sha256_file(path) != hashes[bucket]:
                raise ValueError(f"Source graph changed while compiling {bucket}")
            node, = onnx.load(stage / wrapper(bucket), load_external_data=False).graph.node
            attrs = {item.name: item for item in node.attribute}
            if node.op_type != "EPContext" or attrs["ep_cache_context"].s.decode() != binary(inputs):
                raise ValueError("Unexpected path in shared QNN wrapper")
        record = {"format": 1, "target": TARGET, "onnxruntime": ort.__version__,
                  "onnxruntime_qnn": importlib.metadata.version("onnxruntime-qnn"),
                  "host_backend_sha256": sha256_file(provider["backend_path"]),
                  "graph_sha256": hashes, "files": {p.name: sha256_file(p) for p in stage.iterdir()}}
        (stage / "build.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        read_build(stage, hashes)
        stage.rename(output)
    return record


def _reference_paths(values, buckets):
    result = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not key.isdecimal() or not path or int(key) not in buckets:
            raise ValueError("Expected --host-reference BUCKET=DIRECTORY for a member of the group")
        if int(key) in result:
            raise ValueError(f"Duplicate reference for bucket {key}")
        result[int(key)] = Path(path).resolve()
    return result


def _host_probes(encoder, bucket, directory, graph_digest):
    """Run a standalone embedded context without installing it into the native cache."""
    from laya_npu import _package_version, _qnn_runtime
    import onnx

    ort, qnn = _qnn_runtime()
    build_digest = sha256_file(directory / "build.json")
    path, report = read_bound_context(directory, graph_digest, _package_version(ort, "onnxruntime"),
                                      _package_version(qnn, "onnxruntime-qnn"))
    if path.is_symlink():
        raise ValueError("Standalone reference must be a regular embedded QNN context")
    model = onnx.load(path, load_external_data=False)
    _embedded_attributes(model)
    del model
    session = encoder._create_session(bucket, shared_path=path, share_weights=False)
    values = output_hashes(session, bucket, encoder)
    if sha256_file(path) != report["context_sha256"] or sha256_file(directory / "build.json") != build_digest:
        raise ValueError("Host reference changed during verification")
    return values, {"build_sha256": build_digest, "context_sha256": report["context_sha256"]}


def _reference(manifest, model_dir, native_cache, buckets, target, host_paths):
    """Compute independent probe results in a fresh process with sharing disabled."""
    from laya_npu import QNNEncoder
    from npu.compile_contexts import _config_only_encoder

    paths, metadata = load_bucket_manifest(manifest)
    assets = artifact_metadata(manifest, metadata, paths, model_dir / "model.safetensors")
    hashes = {int(k): v["sha256"] for k, v in assets["models"].items()}
    expected, host_records, backend = {}, {}, None
    for bucket in buckets:
        encoder = QNNEncoder(_config_only_encoder(model_dir), paths, metadata.get("mask_penalty", -100),
                             cache_enabled=True, cache_dir=native_cache, model_hashes=hashes,
                             correction_metadata=metadata.get("htp_conv_offset_correction"))
        key = str(bucket)
        if bucket in host_paths:
            expected[key], host_records[key] = _host_probes(encoder, bucket, host_paths[bucket], hashes[bucket])
        else:
            expected[key] = output_hashes(encoder._get_session(bucket), bucket, encoder)
        identity = qnn_backend_identity(encoder.stats["backend_fingerprint"])
        if backend is not None and identity != backend:
            raise ValueError("Reference probes used different HTP backends")
        backend = identity
        del encoder
        gc.collect()
    data = {"probes": expected, "backend": backend,
            "graph_sha256": {str(b): hashes[b] for b in buckets}}
    if host_records:
        data["host_references"] = host_records
    target.write_text(json.dumps(data), encoding="utf-8")


def _release_groups(sessions):
    # The first wrapper owns the shared binary. Release its dependents first.
    while sessions:
        sessions.popitem()


def _open_group(adapter, directory, report):
    global _incomplete_group
    from laya_npu import _qnn_runtime, _package_version

    buckets = sorted(map(int, report["graph_sha256"]))
    if not adapter.cache_enabled or adapter._resident_sessions:
        raise ValueError("Load shared contexts before inference with the disk context cache enabled")
    if set(adapter._shared_sessions).intersection(buckets):
        raise ValueError("A shared bucket can belong to only one group")
    total = len(adapter._shared_sessions) + len(buckets)
    required = total + int(total < len(adapter.bucket_paths))
    if adapter._resident_limit < required:
        raise ValueError(f"Set LAYA_NPU_RESIDENT_SESSIONS to at least {required} for these shared contexts")
    ort, qnn = _qnn_runtime()
    if (report["onnxruntime"] != _package_version(ort, "onnxruntime")
            or report["onnxruntime_qnn"] != _package_version(qnn, "onnxruntime-qnn")):
        raise ValueError("Shared compiler and board versions differ")
    with _group_lock:
        if _incomplete_group:
            raise RuntimeError("Restart the process after a partial QNN shared-context load")
        if not adapter._shared_sessions:
            weakref.finalize(adapter, _release_groups, adapter._shared_sessions)
        _incomplete_group = True
        times = {}
        for bucket in buckets:
            start = time.perf_counter_ns()
            try:
                adapter._shared_sessions[bucket] = adapter._create_session(
                    bucket, shared_path=directory / wrapper(bucket), share_weights=len(buckets) > 1)
            except Exception as exc:
                if "QNN_COMMON_ERROR_MEM_ALLOC" not in str(exc):
                    raise
                raise RuntimeError(
                    f"QNN_COMMON_ERROR_MEM_ALLOC opening bucket {bucket} in {directory} "
                    f"after pinning {len(adapter._shared_sessions)} graph(s). "
                    "Restart the process. Check memory use, try loading the largest shared binary "
                    "first or pin fewer graphs. LAYA_NPU_SKIP_BUCKETS does not release memory."
                ) from exc
            elapsed = time.perf_counter_ns() - start
            adapter.stats["session_load_ns"] += elapsed
            times[str(bucket)] = elapsed
        _incomplete_group = False
    backend = qnn_backend_identity(adapter.stats["backend_fingerprint"])
    adapter.stats.setdefault("shared_session_load_ns", {}).update(times)
    return backend


def verify(directory, manifest, model_dir, native_cache, *, host_references=()):
    from laya_npu import QNNEncoder
    from npu.compile_contexts import _config_only_encoder

    directory = directory.resolve()
    paths, metadata = load_bucket_manifest(manifest)
    assets = artifact_metadata(manifest, metadata, paths, model_dir / "model.safetensors")
    hashes = {int(k): v["sha256"] for k, v in assets["models"].items()}
    digest = sha256_file(directory / "build.json")
    report = read_build(directory, hashes)
    buckets = sorted(map(int, report["graph_sha256"]))
    host_paths = _reference_paths(host_references, buckets)
    if host_paths and report.get("kind") == "split":
        raise ValueError("Split contexts must be compared against their native cache entries")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        receipt = Path(tmp) / "verification.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_reference, args=(manifest, model_dir, native_cache, buckets, receipt, host_paths))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"Independent context reference worker exited with code {worker.exitcode}")
        reference = json.loads(receipt.read_text(encoding="utf-8"))
        adapter = QNNEncoder(_config_only_encoder(model_dir), paths, metadata.get("mask_penalty", -100),
                             cache_enabled=True, model_hashes=hashes, resident_limit=len(paths),
                             correction_metadata=metadata.get("htp_conv_offset_correction"))
        backend = _open_group(adapter, directory, report)
        actual = {str(b): output_hashes(adapter._get_session(b), b, adapter) for b in buckets}
        if (backend != reference["backend"] or actual != reference["probes"]
                or report["graph_sha256"] != reference["graph_sha256"]):
            raise ValueError("Shared and independent QNN probes, graphs, or board runtimes differ")
        if digest != sha256_file(directory / "build.json") or report != read_build(directory, hashes):
            raise ValueError("Shared context changed during verification")
        reference["build_sha256"] = digest
        receipt.write_text(json.dumps(reference, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        publish_verified(receipt, sha256_file(receipt), directory / "verification.json")
        return reference


def group_record(directory):
    receipt = directory / "verification.json"
    verified = json.loads(receipt.read_text(encoding="utf-8"))
    return {"directory": str(directory.resolve()), "build_sha256": sha256_file(directory / "build.json"),
            "verification_sha256": sha256_file(receipt), "buckets": sorted(map(int, verified["graph_sha256"]))}


def _embedded_attributes(model):
    node, = model.graph.node
    attrs = {a.name: a for a in node.attribute}
    if (node.op_type != "EPContext" or not {"source", "embed_mode", "ep_cache_context"} <= attrs.keys()
            or attrs["source"].s.lower() not in (b"qnn", b"qnnexecutionprovider")
            or attrs["embed_mode"].i != 1 or not attrs["ep_cache_context"].s):
        raise ValueError("Expected an embedded QNN EPContext model")
    return attrs


def _split_embedded(context, stage, bucket):
    """Move the embedded bytes to a sibling file without recompiling the graph."""
    import onnx

    model = onnx.load(context, load_external_data=False)
    attrs = _embedded_attributes(model)
    name = binary([bucket])
    (stage / name).write_bytes(attrs["ep_cache_context"].s)
    attrs["ep_cache_context"].s = name.encode()
    attrs["embed_mode"].i = 0
    onnx.save(model, stage / wrapper(bucket))


def split_native(manifest, model_dir, native_cache, bucket, output):
    """Repack an existing native context and qualify it before publication."""
    from laya_npu import QNNEncoder, _qnn_runtime
    from npu.compile_contexts import _config_only_encoder

    if output.exists():
        raise FileExistsError(output)
    paths, metadata = load_bucket_manifest(manifest)
    if bucket not in paths:
        raise ValueError(f"Bucket {bucket} is absent from the deployment manifest")
    adapter = QNNEncoder(_config_only_encoder(model_dir), paths, metadata.get("mask_penalty", -100),
                         cache_enabled=True, cache_dir=native_cache)
    ort, qnn = _qnn_runtime()
    provider = adapter._provider_options(qnn)
    context = adapter._context_cache_path(bucket, ort, qnn, provider)
    runtime = adapter._backend_fingerprint(ort, qnn, provider)
    digest = sha256_file(context)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "split"
        stage.mkdir()
        _split_embedded(context, stage, bucket)
        if sha256_file(context) != digest:
            raise ValueError("Embedded context changed while splitting its binary")
        report = {"format": 1, "kind": "split", "target": {"htp_arch": provider["htp_arch"]},
                  "onnxruntime": runtime["onnxruntime"], "onnxruntime_qnn": runtime["onnxruntime_qnn"],
                  "native_context_sha256": digest, "graph_sha256": {str(bucket): adapter._graph_digest(bucket)},
                  "files": {file.name: sha256_file(file) for file in stage.iterdir()}}
        (stage / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        result = verify(stage, manifest, model_dir, native_cache)
        stage.rename(output)
    return result


def _check_probe_hashes(probes):
    for key, values in probes.items():
        expected = {str(n) for n in probe_lengths(int(key))}
        if (not isinstance(values, dict) or set(values) != expected
                or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in values.values())):
            raise ValueError(f"Missing or invalid encoder probe evidence for bucket {key}")


def read_verified(directory, hashes):
    """Check the group files and probe evidence without opening a QNN session."""
    verified = json.loads((directory / "verification.json").read_text(encoding="utf-8"))
    report = read_build(directory, hashes)
    record = group_record(directory)
    if (verified["build_sha256"] != record["build_sha256"]
            or verified["graph_sha256"] != report["graph_sha256"]
            or set(verified["probes"]) != set(report["graph_sha256"])):
        raise ValueError("Shared context verification does not match the build")
    _check_probe_hashes(verified["probes"])
    return report, record, verified["backend"]


def load_verified(adapter, setting):
    """Pin all members of each verified group and leave other lengths to the existing LRU."""
    hashes = {bucket: adapter._graph_digest(bucket) for bucket in adapter.bucket_paths}
    records = []
    for item in setting.split(os.pathsep):
        directory = Path(item).resolve()
        report, record, expected_backend = read_verified(directory, hashes)
        backend = _open_group(adapter, directory, report)
        if backend != expected_backend:
            raise ValueError("The shared context was verified on another QNN runtime")
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    host = commands.add_parser("build")
    host.add_argument("--graphs", type=Path, nargs="+", required=True)
    host.add_argument("--output-dir", type=Path, required=True)
    pi = argparse.ArgumentParser(add_help=False)
    pi.add_argument("--manifest", type=Path, required=True)
    pi.add_argument("--model-dir", type=Path, required=True)
    pi.add_argument("--native-cache", type=Path, required=True)
    check = commands.add_parser("verify", parents=[pi])
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--host-reference", action="append", default=[], metavar="BUCKET=DIRECTORY",
                       help="Use an independently compiled host context on the Pi for this graph's comparison")
    split = commands.add_parser("split", parents=[pi])
    split.add_argument("--bucket", type=int, required=True)
    split.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.graphs, args.output_dir)
    elif args.command == "split":
        result = split_native(args.manifest, args.model_dir, args.native_cache, args.bucket, args.output_dir)
    else:
        result = verify(args.bundle, args.manifest, args.model_dir, args.native_cache,
                        host_references=args.host_reference)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
