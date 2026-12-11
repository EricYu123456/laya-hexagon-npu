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
