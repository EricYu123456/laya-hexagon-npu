# Switching NPU input lengths on Rubik Pi 3

Retaining all four short graphs eliminated reloads on all 20 timed requests. With shared weights the four cases took **278–837 ms**, down from **2.05–3.46 s** with a single resident graph. The three NPU runs produced identical answers, probabilities and token usage. The largest difference from original CPU Laya on these cases was 0.38% total variation.

## Alternating requests

Each worker processed the four cases once, then repeated the cycle five times. Each cell shows the median time for a complete `agent.predict`, including tokenization and the CPU head. CPU medians in the table come from the shared run's paired CPU worker. The last column divides those times by the shared NPU times.

| Request | Tokens | Single NPU slot | Four independent slots | Shared weights | Native CPU | CPU / shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alarm | 166 | 2463 ms | 409 ms | 426 ms | 862 ms | 2.02× |
| Refund | 51, 47 | 2050 ms | 268 ms | 278 ms | 605 ms | 2.18× |
| Card routing | 199 | 2765 ms | 543 ms | 550 ms | 1003 ms | 1.82× |
| Action | 287 | 3462 ms | 811 ms | 837 ms | 1408 ms | 1.68× |

The independent sessions had slightly faster warm medians here. The shared binary used less memory and moved context loading into initialization. All three runs used the six-length deployment manifest, mapped checkpoint and selected final queries. Each backend ran separately on cores 4–7 with four PyTorch threads. Each benchmark had a 4 GiB cgroup limit. Its peak includes both workers in succession and charged file-cache pages.

| NPU mode | Agent load | Agent load + first cycle | Benchmark memory peak | Timed session loads |
| --- | ---: | ---: | ---: | ---: |
| [One slot](mixed-single-v3.json.gz) | 10.06 s | 20.72 s | 2.10 GiB | 20 |
| [Four independent](mixed-resident-v3.json.gz) | 10.36 s | 20.33 s | 3.30 GiB | 0 |
| [Four shared](mixed-shared-v3.json.gz) | 16.16 s | 18.24 s | 2.27 GiB | 0 |

The first cycle sums four unmeasured warmup predictions in each fresh process. OS file-cache state can vary. Use the [switching plan](../evaluation-plans/pi-latency-switch.json) with the [benchmark instructions](../../docs/pi-latency.md) and [shared context setup](../../docs/host-contexts.md). The shared run allowed five slots, with four pinned and one available for an independent long graph. These requests exercised only the four pinned graphs. A separate attempt to keep six independent embedded sessions resident exceeded 4 GiB during the 1024-token load.

## Encoder-only comparison

For each graph the verifier compared three synthetic padded or full-length inputs against independently compiled native contexts in another process. All 12 output hashes matched. See the [build record](build.json) and [verification receipt](verification.json). The experimental host compiler used the same QNN sharing options as `npu.shared_context build`.

In an additional six-cycle test, every output matched its independent reference. The median time to select or load a session after the first cycle was 1944.9 ms with [one slot](switch-single.json.gz), 0.070 ms with [four independent slots](switch-four.json.gz) and 0.068 ms with [shared weights](switch-shared.json.gz). These times exclude the actual encoder computation. The [memory counters](cgroup.json) cover each separate test.

## Steady requests

The [deployed settings](deployed-pinned-v1.json.gz) used 768 and 1024 capacities and the original head. The [short graph candidate](selected-v1.json.gz) used six capacities, two resident slots and selected queries. With a fixed input, the alarm improved from 1749 to 415 ms and the refund from 3339 to 270 ms. On the 630-token workflow the candidate achieved 1.84× against CPU with a maximum per-answer difference of 4.57%. On the [four smallest cases](tiny-v1.json.gz), all decisions matched, total variation stayed at or below 0.55% and speedups ranged from 2.64× to 2.96×. These small samples complement the [nine-suite historical analysis](../short-input-2026-12-12/), which used the full head.
