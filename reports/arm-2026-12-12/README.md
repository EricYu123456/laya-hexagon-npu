# Rubik Pi 3 measurements of the optional Arm decision layer

The [Arm implementation](../../docs/arm-head.md) saved **18–26 ms** on three complete predictions after a one-second pause. It helped all three cases, but only the two-question refund request reached 2× in this test. The four shorter examples below passed both targets.

## Matched comparison

Both runs used the same seven pinned graphs, per-question routing, a mapped checkpoint, sustained QNN performance and selection of the final query positions. The first run used FP32 throughout the CPU decision layer. The second used FP16 projection blocks with FP32 accumulation in its first layer. The NPU encoder and the original CPU baseline were unchanged.

| Request | Tokens | [FP32](seven-arm-0.json.gz) CPU / NPU (ms) | [Arm](seven-arm-1.json.gz) CPU / NPU (ms) | Arm speedup | Arm max TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alarm | 166 | 804 / 489 | 795 / 463 | 1.72× | <0.001% |
| Refund | 51 + 47 | 653 / 262 | 638 / 244 | 2.62× | 0.060% |
| Card routing | 199 | 877 / 467 | 883 / 447 | 1.97× | 0.281% |

The [short plan](seven-tiny-v7.json.gz) used the same Arm configuration, with no pause. All requests used the 56-token graph.

| Request | Tokens | CPU / NPU (ms) | Speedup | Max TV |
| --- | ---: | ---: | ---: | ---: |
| English | 36 | 392 / 143 | 2.74× | <0.001% |
| Chinese | 38 | 431 / 146 | 2.95× | 0.550% |
| Choice | 30 | 379 / 140 | 2.71× | 0.220% |
| Single option | 16 | 354 / 129 | 2.75× | <0.001% |

Each speedup divides that run's original CPU median by its NPU median before rounding. Total variation (TV) measures how much probability mass moved relative to the original CPU answer. Every decision matched in these small samples. The experiment can change probabilities. It stays disabled by default.

## What was measured

All three runs used four threads on cores 4–7, NPU first, one warmup per case and five timed samples per case in alternating order. Timings exclude the pause and agent startup (18.87–19.81 seconds for NPU). All 50 timed predictions reused resident sessions. The [memory counters](cgroup.json) show no out-of-memory events under a 4 GiB per-job limit. The peak includes filesystem cache and varies across runs.

The first group contains [56, 168, 192, 200 and 288](short-pinned-v7/verification.json). The second contains [768 and 1024](../transitions-2026-12-12/shared-long-v3/verification.json). The receipts record probe hashes from the Pi. The model files, compiled contexts and Arm library are excluded. See the [build instructions](../../docs/arm-head.md) for the pinned source revision and example commands.

## Replay without a Pi

Run from the repository root. The audit checks all timed records and recomputes the scores. A speed miss only sets a failing exit code when the corresponding gate is requested.

```bash
d=reports/arm-2026-12-12
(cd "$d" && sha256sum -c SHA256SUMS)
for mode in 0 1; do
  python audit_pinned.py "$d/seven-arm-$mode.json.gz" \
    --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route
done
python audit_pinned.py "$d/seven-tiny-v7.json.gz" --plan reports/evaluation-plans/pi-latency-short.json
python -m unittest discover -s tests -p test_arm_report.py
```
