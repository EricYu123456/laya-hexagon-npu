# Experimental Arm decision layer

On the Rubik Pi 3 the [matched comparison](../reports/arm-2026-12-12/) saved 18–26 ms per prediction across three requests. Four shorter examples ran at 2.71–2.95× native CPU speed with this option enabled.

Laya uses a CPU decision head after the NPU encoder. In the first of its two Transformer layers, the optional Arm implementation splits the four large linear projections into blocks of 128 input features. Each block uses an Arm KleidiAI FP16 kernel. The code adds partial dot products in FP32 and includes the bias once. Attention, normalization, residual additions, the selected final layer and scoring stay in FP32.

This can change the returned probabilities and decisions. The default is off. Use the same setting for measurement, qualification and any service replay. The graph cache is unaffected. A qualification using the full FP32 head cannot qualify this variant.

## Build for the Pi

Use AArch64 Linux with FP16 vector arithmetic, the OpenMP runtime and a GCC-compatible compiler. The build uses the following pinned source revision. The optional library is built locally and excluded from Git.

```bash
mkdir -p .work
git clone https://github.com/ARM-software/kleidiai.git .work/kleidiai
git -C .work/kleidiai checkout --detach 22b017192033ee1d2189935b01c678fa3d7faa4d
KLEIDIAI="$PWD/.work/kleidiai" bash npu/build_arm_projection.sh
```

For a cross build on x86-64 Linux, use the same checkout and set `CC=aarch64-linux-gnu-gcc` on the last command. Copy `npu/liblaya_arm_projection.so` to the same location on the Pi and check its SHA-256 against the build output. Use an AArch64 toolchain compatible with the target's C and OpenMP runtimes. The build uses Arm's [KleidiAI](https://github.com/ARM-software/kleidiai/tree/22b017192033ee1d2189935b01c678fa3d7faa4d) microkernel. Refer to the upstream license for that dependency.

## Test and measure

Use the same activated Pi environment, graph manifest and verified contexts as for the [latency comparison](pi-latency.md). The optional kernel test uses synthetic inputs with partial tiles. It runs when the native library is present on AArch64.

```bash
OMP_NUM_THREADS=4 python -m unittest discover -s tests -p test_arm_head.py -v
export LAYA_NPU_SELECTED_HEAD=1
LAYA_NPU_ARM_HEAD=1 python -m npu.doctor --require-cached
for mode in 0 1; do
  LAYA_NPU_ARM_HEAD="$mode" taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route \
    --pattern alternating --npu-first --idle-seconds 1 --repeats 5 \
    --require-no-reloads --output ".work/arm-$mode.json"
done
```

Compare the end-to-end medians, the matching CPU baseline and each answer. A short latency plan gives limited evidence. Before deployment, export `LAYA_NPU_ARM_HEAD=1` and run the [full qualification](one-percent-qualification.md) in a fresh directory. It records the library digest, freezes the adapter and checks that the Arm layer actually ran. If you rebuild the library, repeat qualification with the new digest. The service exposes `arm_head_sha256` on `/health` when enabled. Unset `LAYA_NPU_ARM_HEAD` to restore FP32 projections.
