# Compile a Rubik Pi 3 context on WSL2

A QNN context is the model graph compiled for the Hexagon processor. You can compile a corrected ONNX graph in an x86-64 Linux environment and test the resulting binary on the Pi. The instructions below use bucket 192 as an example. Use paths to the same previously calibrated graph on both machines.

## Build on the host

Activate the Python 3.12 environment used for the [graph build](build-fidelity.md). Install the matching host plugin and make its QNN libraries visible to the loader.

```bash
python -m pip install onnxruntime==1.30.0 onnxruntime-qnn==2.5.0
QNN_LIB=$(python -c 'import onnxruntime_qnn as q; from pathlib import Path; print(Path(q.get_qnn_htp_path()).parent)')
export LD_LIBRARY_PATH="$QNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m npu.compile_host_context build \
  --graph .work/192/corrected/backbone_192_a16w8.onnx \
  --output-dir .work/host-192
```

The output directory contains an embedded `context.onnx` and a `build.json` with the source and binary SHA-256 hashes, compiler options, and ORT and QNN versions. The compiler targets HTP V68, SoC model 35 and 2 MiB of VTCM, the accelerator's on-chip working memory. The default graph-finalization mode is 0. You can select modes 1–3 with `--optimization` and compare the timings on your board. [QNN execution provider options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md)

## Offload compilation of the calibration probes

During [graph preparation](build-fidelity.md), `calibrate_conv_offsets prepare` creates `zero_probes.onnx` and `probe_manifest.json`. Copy the probe graph to the host and compile it in the environment above.

```bash
python -m npu.compile_host_context build \
  --graph .work/192/probes/zero_probes.onnx --output-dir .work/host-probes-192
```

Copy the complete `host-probes-192` directory back to the Pi. Keep the original probe graph and manifest together. From the activated Pi environment, run

```bash
source npu/env.sh
python -m npu.calibrate_conv_offsets run \
  --out .work/192/probes --host-bundle .work/host-probes-192
```

The Pi measures the original graph on the CPU and the compiled probes on the physical HTP. The runner checks the source and context hashes, target, package versions and tensor signatures. The usual spatial validation still runs. The result and the corrected model manifest record the host compilation details. Continue with the same `calibrate_conv_offsets apply` command as for a Pi build.

## Verify and use the context on a Pi

Copy the complete `host-192` directory to the Pi. Start from a source graph and deployment manifest that passed hardware Conv calibration. For the comparison, specify a cache produced by the Pi from that source. A cache miss compiles the native reference and requires the usual build memory.

```bash
source .venv/bin/activate
source npu/env.sh
python -m npu.compile_host_context verify-install \
  --manifest .work/192/corrected/manifest.json --model-dir models/multilingual \
  --bucket 192 --bundle .work/host-192 \
  --native-cache .work/native-cache --install-cache .work/verified-host-cache
```

The verifier checks the graph, checkpoint, runtime, and binary hashes. It runs the same padded and full-length inputs through the native and host-built contexts under strict HTP execution. All encoder output bytes must match for the selected probes. Only then does it publish the entry to the separate installation cache. An existing entry with different content causes an error.

Set `LAYA_NPU_CACHE_DIR` to the verified cache to use the result with normal inference. Prepare the other buckets in the manifest before timing their first requests. Use the [Pi latency benchmark](pi-latency.md) and [whole-model fidelity suites](one-percent-qualification.md) to test actual decisions and end-to-end speed. Binary equivalence on three encoder probes covers those specific inputs.

## Keep several input lengths in one binary

For frequent length changes, QNN can compile several graphs together and store their common weights once. The following example assumes a deployment manifest with 64, 192, 256, 384, 768 and 1024 token capacities. Run the build in the host environment above, using the four corrected models from that manifest.

```bash
python -m npu.shared_context build --output-dir .work/short-group --graphs \
  .work/64/corrected/backbone_64_a16w8.onnx \
  .work/192/corrected/backbone_192_a16w8.onnx \
  .work/256/corrected/backbone_256_a16w8.onnx \
  .work/384/corrected/backbone_384_a16w8.onnx
```

Copy the whole output directory to the Pi. Keep the small ONNX wrappers, binary and build receipt together. From the activated Pi environment, point the verifier at a cache populated by `npu/compile_contexts.py` for the same models.

```bash
source npu/env.sh
export LAYA_NPU_MANIFEST="$PWD/.work/candidate.json"
export LAYA_NPU_CACHE_DIR="$PWD/.work/native-cache"
python -m npu.shared_context verify \
  --manifest "$LAYA_NPU_MANIFEST" --model-dir models/multilingual \
  --native-cache "$LAYA_NPU_CACHE_DIR" --bundle .work/short-group
```

The verifier starts a fresh process for the independent contexts and compares the raw encoder outputs on three lengths per graph. A successful comparison creates `verification.json` in the group directory. If a native entry is missing, the reference process will compile it. Budget extra time and memory for that step.

```bash
export LAYA_NPU_SHARED_CONTEXT="$PWD/.work/short-group"
export LAYA_NPU_RESIDENT_SESSIONS=5
export LAYA_NPU_MAPPED_CHECKPOINT=1
python benchmark_latency.py --pattern alternating --repeats 5 \
  --plan reports/evaluation-plans/pi-latency-switch.json --output .work/switch.json
```

The four shared sessions load together at agent startup and stay resident for the life of the agent. The fifth slot handles 768 and 1024 through the normal disk cache. To pin multiple disjoint groups, separate their directory paths with `:` on Linux. Allow one slot per shared graph plus at least one more if any graphs remain independent. Startup checks the deployment graph hashes, wrapper and binary hashes, verification receipt, HTP backend and runtime versions. Restart the process after a partial group load because QNN tracks the remaining graphs by name across sessions.

The optional mapped checkpoint loader builds the model structure on PyTorch's metadata-only device and runs the pinned Laya compatibility checks. It keeps the original embedding table mapped from the checkpoint, converts only the token rows used by each request to FP32, and runs the decision layers in FP32. This saves memory for resident sessions. Measure both startup and steady-state memory with the actual checkpoint and context group.

## Pin long graphs without compiling them again

An embedded QNN cache entry puts its entire binary inside the ONNX file. Loading several such models can produce a large temporary memory peak. The `split` command copies the QNN bytes into a sibling file, then verifies three encoder probes against the original cache entry before publishing the directory. The original cache entry stays in place. Each long graph still has its own weights.

Run this on the Pi after preparing the native entries and verifying the short group above. Each output directory must be new.

```bash
for width in 768 1024; do
  python -m npu.shared_context split --bucket "$width" \
    --manifest "$LAYA_NPU_MANIFEST" --model-dir models/multilingual \
    --native-cache "$LAYA_NPU_CACHE_DIR" --output-dir ".work/split-$width" || break
done
export LAYA_NPU_SHARED_CONTEXT="$PWD/.work/short-group:$PWD/.work/split-768:$PWD/.work/split-1024"
export LAYA_NPU_RESIDENT_SESSIONS=6
export LAYA_NPU_MAPPED_CHECKPOINT=1
export LAYA_NPU_SELECTED_HEAD=1
```

This configuration pays the loading cost at startup. Check `session_creations`, `session_evictions` and per-request `session_loads` in the latency report. With all six graphs pinned, expect six creations, zero evictions and zero loads during requests. The selected head is an independent opt-in optimization. Re-run whole-model comparisons when enabling it.

## Check a deployment without opening the NPU

Run the setup check on the Pi with the same Python environment, model files and exported variables as the service. It reads local files and process information. It never downloads weights, registers a QNN provider, opens an inference session or writes a cache entry.

```bash
source .venv/bin/activate
set -a
source service.env
set +a
source npu/env.sh
python -m npu.doctor
python -m npu.doctor --json --require-cached
```

Override `--manifest` or `--model-dir` to check another build. The report lists core package versions, the FastRPC device and daemon, available memory and swap, the tightest visible cgroup limit, free disk space at the checkout, graph hashes and the expected context for each length. The cgroup limit applies to the process running the check. A service started by systemd may have a different limit.

| State | Interpretation |
| --- | --- |
| `verified_group` | The group files, build hashes, probe receipt and backend identity agree with the deployment. |
| `cache_present` | A nonempty native file exists at the path calculated by the inference adapter. Use `--verify-reload` during native cache preparation to check whether it actually opens. |
| `cache_missing` | No nonempty file exists at the expected location. Check the path and prepare the cache before starting the service. |
| `cache_disabled` | This configuration can compile during inference. Review `LAYA_NPU_CONTEXT_CACHE`. |

An error returns exit status 1. Missing or disabled caches also return 1 with `--require-cached`. A successful static check cannot establish that the DSP will execute a graph or that a prediction will fit the available memory. Follow it with a real prediction and inspect the service counters.

## Test sustained performance across idle periods

With every graph pinned, set `LAYA_NPU_SUSTAINED=1` to request QNN's `sustained_high_performance` mode for the running agent. The default remains `burst`. This option applies only when opening a verified set of resident contexts. It does not change the on-disk cache key for ordinary inference, rebuild a graph, or modify system power settings. Monitor temperature and power on the target device before adopting a sustained performance request.

The flag in `/health`, qualification plans and latency reports records the requested mode. Inspect the QNN logs and compare elapsed times to confirm what the board actually delivers. Check output fidelity with the mode you intend to use.

```bash
for mode in 0 1; do
  LAYA_NPU_SUSTAINED="$mode" taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route \
    --pattern alternating --idle-seconds 1 --npu-first --repeats 5 --require-no-reloads \
    --output ".work/power-$mode-1.json"
done
```

## Measure the cost of changing input length

After pinning all six lengths, run a balanced sequence on the board.

```bash
taskset -c 4-7 python benchmark_latency.py --pattern transitions --repeats 3 \
  --plan reports/evaluation-plans/pi-latency-transitions.json --npu-first \
  --require-no-reloads --output .work/transitions.json
```

Each case uses one question and a distinct graph in the six-length configuration. After warmup, each backend executes all 36 ordered pairs three times, including six same-graph pairs per round. The prior request doubles as the source of the next pair. Both backends see the same sequence. With other graph sets, use `--cases` or supply a plan with one case per length of interest.

The harness shuffles the transitions in each round using the zero-based round index as its seed. The same-graph samples represent immediate repetition within a mixed workload. Use a separate `--pattern steady` run to measure sustained repetition.

For a regression test against the exact same artifacts, add `--expect-pinned .work/transitions.json` to a second run with a fresh output path. This accepts a prior latency report in JSON or gzip format. It checks the canonical manifest, checkpoint and graph hashes, group order and verification receipts, resident limit, mapped checkpoint, selected head and per-question routing. All graphs must already be resident before warmup and stay resident through the final prediction. An independently rebuilt group may have a different receipt or binary hash. Verify the new group and record a fresh baseline in that case.

In `transitions`, `delta_vs_same_bucket_ms` subtracts the median time for repeating the destination from the median time for reaching it from the specified source. For example, compare 1024 → 64 with 64 → 64. This controls for how much work the destination itself requires. Small negative differences are possible with timing noise. The report also records session creations during each pair, time to select the session, and time inside the encoder runtime. Selection includes any time spent loading sessions. Use the raw samples and more repeats when the differences are small.

## Compare length sets on a second workload

The original seven speed cases informed the choice of experimental graph lengths. Run this additional plan before drawing conclusions from those cases alone.

```bash
taskset -c 4-7 python benchmark_latency.py --pattern alternating --repeats 3 \
  --plan reports/evaluation-plans/pi-latency-suites.json --npu-first \
  --require-no-reloads --output .work/suites-latency.json
```

This plan takes one complete request from each historical suite. It excludes the original speed fixtures and the typed calibration and development rows. Among the remaining zero-based indices it chooses the smallest SHA256 of `2026-12-12/<suite>/<index>` in UTF-8. The sampling test checks the selection independently of timings and answer differences. The underlying suites have been used in development. Nine requests only provide a cross-check and cannot describe a production traffic distribution.

## Compare a shared graph to a standalone host build

The largest graph can be expensive to compile on the Pi. If a native cache entry is unavailable, compile that graph independently with `npu.compile_host_context build` on x86 in addition to building the shared group. Copy both bundles to the board. For example, to compare a shared 768/1024 group to a native 768 reference and an independently compiled host 1024 reference, run this on the Pi.

```bash
python -m npu.shared_context verify --bundle .work/long-group \
  --manifest "$LAYA_NPU_MANIFEST" --model-dir models/multilingual \
  --native-cache "$LAYA_NPU_CACHE_DIR" --host-reference 1024=.work/standalone-1024
```

The optional flag can be repeated for distinct members. Both builds run on the actual Pi HTP in separate processes. The comparison checks that weight sharing preserves the sampled encoder outputs. For each supplied host reference, `verification.json` records the standalone build and context hashes under `host_references`. Those entries establish agreement between two host builds. A native compiler comparison still requires omitting the flag for that length. The standalone host files stay separate from the native disk cache. The `split` command always uses a native reference.
