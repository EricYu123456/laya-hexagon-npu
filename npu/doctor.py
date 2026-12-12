"""Check a Rubik Pi deployment without loading a model or creating QNN sessions."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]


def memory_info(proc=Path("/proc"), hierarchy=Path("/sys/fs/cgroup")):
    """Return host availability and the smallest visible cgroup v2 hard limit."""
    result = {}
    for row in (proc / "meminfo").read_text().splitlines():
        key, _, value = row.partition(":")
        if key in ("MemAvailable", "SwapFree"):
            result[key] = int(value.split()[0]) * 1024
    limits = []
    for row in (proc / "self/cgroup").read_text().splitlines():
        if not row.startswith("0::/"):
            continue
        path = hierarchy / row[4:]
        if ".." in path.parts or not path.is_relative_to(hierarchy):
            continue
        while True:
            limit = path / "memory.max"
            if limit.is_file():
                value = limit.read_text().strip()
                if value != "max":
                    limits.append(int(value))
            if path == hierarchy:
                break
            path = path.parent
    result["cgroup_limit"] = min(limits, default=None)
    return result


def check_driver():
    device = Path("/dev/fastrpc-cdsp")
    if not device.is_char_device() or not os.access(device, os.R_OK | os.W_OK):
        raise RuntimeError("Check /dev/fastrpc-cdsp and the current user's device permissions")
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            if path.read_text(errors="replace").strip() == "cdsprpcd":
                return "FastRPC device accessible and cdsprpcd running"
        except OSError:
            continue  # The process may have exited.
    raise RuntimeError("Check the cdsprpcd service on the Pi")


def versions():
    expected = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        name, sep, value = line.partition("==")
        if sep and name in {"onnxruntime", "onnxruntime-qnn", "laya", "torch", "transformers"}:
            expected[name] = value
    issues = []
    for name, pinned in expected.items():
        try:
            version = importlib.metadata.version(name).split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            version = "missing"
        if version != pinned:
            issues.append(f"{name} {version} (expected {pinned})")
    if issues:
        raise RuntimeError(", ".join(issues) + ". Check the active venv and requirements.txt")
    return expected


def read_assets(manifest, model_dir):
    from npu.fidelity_runtime import artifact_metadata, load_bucket_manifest

    paths, metadata = load_bucket_manifest(manifest)
    assets = artifact_metadata(manifest, metadata, paths, model_dir / "model.safetensors")
    return paths, metadata, {b: assets["models"][str(b)]["sha256"] for b in paths}


def pinned_buckets(hashes, backend, setting, limit, require_all, cache_enabled):
    from npu.shared_context import read_verified

    if limit < 1:
        raise ValueError("LAYA_NPU_RESIDENT_SESSIONS must be positive")
    pinned = {}
    if setting:
        if not cache_enabled:
            raise ValueError("Shared groups require LAYA_NPU_CONTEXT_CACHE=1")
        for entry in setting.split(os.pathsep):
            directory = Path(entry).resolve()
            build, record, verified = read_verified(directory, hashes)
            if verified != backend or any(build[k] != backend[k] for k in ("onnxruntime", "onnxruntime_qnn")):
                raise ValueError(f"Check QNN versions and backend hashes for {directory}")
            for width in record["buckets"]:
                if width in pinned:
                    raise ValueError(f"Bucket {width} belongs to multiple pinned groups")
                pinned[width] = directory
    if require_all and set(pinned) != set(hashes):
        raise ValueError("Pin every bucket for per-question routing, skipped lengths or sustained mode")
    required = len(pinned) + int(len(pinned) < len(hashes))
    if limit < required:
        raise ValueError(f"Set LAYA_NPU_RESIDENT_SESSIONS to at least {required}")
    return pinned


def context_plan(paths, metadata, hashes, model_dir):
    # Import the actual adapter only after checking the model files. Its cache
    # identity includes provider options, graph bytes and the active backend.
    import onnxruntime as ort
    import onnxruntime_qnn as qnn
    from laya_npu import QNNEncoder
    from npu.compile_contexts import _config_only_encoder
    from npu.fidelity_runtime import boolean_setting, qnn_backend_identity, routing_buckets, validate_correction_backend

    flags = {key: boolean_setting("LAYA_NPU_" + key, False)
             for key in ("MAPPED_CHECKPOINT", "SELECTED_HEAD", "PER_QUESTION", "SUSTAINED", "ARM_HEAD")}
    if flags["ARM_HEAD"]:
        if not flags["SELECTED_HEAD"]:
            raise ValueError("LAYA_NPU_ARM_HEAD requires LAYA_NPU_SELECTED_HEAD=1")
        from npu.arm_head import load_kernel
        load_kernel()
    limit = int(os.environ.get("LAYA_NPU_RESIDENT_SESSIONS", "1"))
    adapter = QNNEncoder(_config_only_encoder(model_dir), paths, model_hashes=hashes, resident_limit=limit,
                         correction_metadata=metadata.get("htp_conv_offset_correction"), sustained=flags["SUSTAINED"])
    options = adapter._provider_options(qnn)
    runtime = adapter._backend_fingerprint(ort, qnn, options)
    if not all(k in runtime for k in ("stub_sha256", "skel_sha256")):
        raise ValueError("Source npu/env.sh to select the HTP stub and skeleton")
    for width, expected in adapter._correction_runtimes.items():
        validate_correction_backend(expected, runtime, width)
    skip = os.environ.get("LAYA_NPU_SKIP_BUCKETS")
    routes = routing_buckets(paths, skip)
    pinned = pinned_buckets(hashes, qnn_backend_identity(runtime), os.environ.get("LAYA_NPU_SHARED_CONTEXT"),
                            limit, flags["PER_QUESTION"] or flags["SUSTAINED"] or bool(skip), adapter.cache_enabled)
    rows = []
    for width in sorted(paths):
        if width in pinned:
            state, path = "verified_group", pinned[width]
        elif not adapter.cache_enabled:
            state, path = "cache_disabled", paths[width]
        else:
            path = adapter._context_cache_path(width, ort, qnn, options)
            state = "cache_present" if path.is_file() and path.stat().st_size > 0 else "cache_missing"
        rows.append({"bucket": width, "state": state, "path": str(path)})
    return {"graphs": rows, "resident_limit": limit, "flags": flags, "routing_buckets": routes}


def diagnose(manifest, model_dir):
    errors, warnings, info = {}, [], {}
    for label, check in (("packages", versions), ("driver", check_driver), ("memory_bytes", memory_info),
                         ("disk_free_bytes", lambda: shutil.disk_usage(ROOT).free)):
        try:
            info[label] = check()
        except (OSError, RuntimeError, ValueError, IndexError) as error:
            errors[label] = str(error)
    try:
        inputs = read_assets(manifest, model_dir)
        info["graph_sha256"] = inputs[2]
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
        errors["models"] = f"{error}. Check the manifest, checkpoint and corrected graphs in docs/build-fidelity.md"
    else:
        try:
            info["contexts"] = context_plan(*inputs, model_dir)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors["contexts"] = str(error)
    plan = info.get("contexts", {})
    graphs = plan.get("graphs", [])
    ready = bool(graphs) and all(row["state"] in {"cache_present", "verified_group"} for row in graphs)
    if graphs and not ready:
        warnings.append("Some graphs may compile at first use. Prepare them outside the service memory limit.")
    if len(graphs) > plan.get("resident_limit", 0):
        warnings.append("Changing input length can evict a session. See docs/host-contexts.md for pinning.")
    return {"checks": info, "errors": errors, "warnings": warnings, "all_context_files_present": ready,
            "next_step": "Fix the reported errors and repeat this check." if errors else
                         "Run a real NPU prediction to verify loading and execution." if ready else
                         "Check cache settings and run npu/compile_contexts.py --verify-reload with the same manifest."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(os.environ.get(
        "LAYA_NPU_MANIFEST", ROOT / "npu/fidelity/manifest.json")))
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/multilingual")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    parser.add_argument("--require-cached", action="store_true", help="Also fail for missing or disabled caches")
    args = parser.parse_args(argv)
    report = diagnose(args.manifest.resolve(), args.model_dir.resolve())
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for label, value in report["checks"].items():
            if label == "contexts":
                print(f"[info] resident limit {value['resident_limit']}  {value['flags']}")
                routes = value["routing_buckets"]
                print(f"[info] active graph lengths {routes}")
                for row in value["graphs"]:
                    note = " (skipped, still loads at startup)" if row["bucket"] not in routes else ""
                    print(f"[{row['state']}] {row['bucket']}{note}  {row['path']}")
            elif label == "graph_sha256":
                print(f"[ok] Checked {len(value)} graph files and the checkpoint")
            else:
                print(f"[ok] {label}  {value}")
        for warning in report["warnings"]:
            print(f"[warning] {warning}")
        for label, message in report["errors"].items():
            print(f"[error] {label}  {message}")
        print(report["next_step"])
    return int(bool(report["errors"]) or (args.require_cached and not report["all_context_files_present"]))


if __name__ == "__main__":
    sys.exit(main())
