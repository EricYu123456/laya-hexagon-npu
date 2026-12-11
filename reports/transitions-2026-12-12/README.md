# Switching graph lengths on Rubik Pi 3

**All 90 length changes and 18 same-length controls completed without a reload.** The median time to select the resident graph across changes was **0.0071 ms**, with a maximum of **0.0146 ms** rounded up. Startup took 19.82 seconds, including 7.25 seconds opening six sessions. Once loaded, running the encoder and the CPU decision layers accounts for most of the elapsed time.

The [transition workload](../evaluation-plans/pi-latency-transitions.json) uses one question per request. The NPU and original CPU Laya both ran on cores 4–7 with four threads. Both followed the same sequence with one warmup per case and three shuffled rounds covering all 36 ordered pairs. Each destination has 18 timed samples. The NPU worker disabled CPU encoder fallback. All decisions matched. The 352- and 630-token questions had probability differences over the 1% limit.

| Input | Tokens | Graph | Native CPU median | NPU median | Speedup | Total variation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refund department | 51 | 64 | 404 ms | 141 ms | 2.87× | 0.06% |
| Alarm | 166 | 192 | 872 ms | 415 ms | 2.10× | 0.00% |
| Card routing | 199 | 256 | 1005 ms | 534 ms | 1.88× | 0.28% |
| Severity | 352 | 384 | 1716 ms | 816 ms | 2.10× | 1.01% |
| Customer action | 630 | 768 | 3310 ms | 1839 ms | 1.80× | 3.06% |
| Long action | 1024 | 1024 | 6252 ms | 2599 ms | 2.40× | 0.81% |

## Does the previous length change end-to-end latency?

Each cell is the median prediction time in milliseconds after the specified source, minus the median for immediately repeating that **same destination**. Positive values mean slower. Negative values mean faster. For example, 1024 → 64 took 130.74 ms compared with 150.19 ms for 64 → 64. Each cell uses only three samples. Clock state and ordinary timing variation can affect the differences, so these measurements cannot establish a fixed penalty for any pair.

| From ↓ / To → | 64 | 192 | 256 | 384 | 768 | 1024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0 | −5.9 | +11.7 | +12.6 | +16.3 | +5.3 |
| 192 | −4.1 | 0 | +6.3 | +9.3 | +34.5 | +25.1 |
| 256 | −3.2 | +0.6 | 0 | −1.7 | +39.1 | −6.3 |
| 384 | −10.4 | −6.5 | +0.3 | 0 | +16.9 | −3.0 |
| 768 | −15.8 | −22.1 | −20.5 | −11.1 | 0 | −15.4 |
| 1024 | −19.4 | −26.9 | −19.5 | −23.4 | −25.6 | 0 |

## Requests separated by idle time

The idle tests used **both** refund questions. Each backend waited the specified time immediately before each timed prediction. The wait itself was outside the timer. These are medians of five complete predictions per request, with identical NPU results across runs. The zero-delay run alternated all seven [original fixtures](../evaluation-plans/pi-latency-all.json). The delayed runs alternated only the three listed cases, so the workload preceding a request also changed. No measured prediction opened a session.

| Case | Pause | CPU | NPU | Speedup | Time in NPU runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alarm | 0 s | 899 ms | 398 ms | 2.26× | 287 ms |
| Alarm | 1 s | 809 ms | 449 ms | 1.80× | 307 ms |
| Alarm | 10 s | 794 ms | 479 ms | 1.66× | 341 ms |
| Refund | 0 s | 612 ms | 265 ms | 2.31× | 152 ms |
| Refund | 1 s | 623 ms | 295 ms | 2.11× | 173 ms |
| Refund | 10 s | 663 ms | 317 ms | 2.09× | 197 ms |
| Card routing | 0 s | 1031 ms | 544 ms | 1.89× | 409 ms |
| Card routing | 1 s | 876 ms | 592 ms | 1.48× | 443 ms |
| Card routing | 10 s | 887 ms | 598 ms | 1.48× | 451 ms |

The QNN runtime logged warnings about identifying the HTP architecture and applying the requested power configuration. The observed slowdowns include longer times inside `session.run`. This test does not isolate the effect of power management.

## Sharing weights for the two longest lengths

A separate [seven-request comparison](six-mixed-shared.json.gz) used one shared binary for 768 and 1024 alongside the four-length group. The [verification receipt](shared-long-v3/verification.json) records exact agreement on three encoder probes per graph against native cache entries. All seven NPU responses matched the [previous results](../pinned-2026-12-12/), with 35 timed predictions and zero reloads. Startup took 23.94 seconds, including 5.22 seconds to open the long pair. With independent long binaries the earlier run took 23.32 seconds, including 5.07 seconds for the long sessions. Sharing the long pair did not improve startup in these runs.

The [memory counters](cgroup.json) include file cache. The transition run peaked at 2.38 GiB. The zero-delay job included the long-pair verification and speed run in the same 4 GiB cgroup and reached the limit without an out-of-memory kill. All other listed jobs finished below the limit.

## Reproduction and audit

Use the [six resident graphs and selected FP32 head](../../docs/host-contexts.md#pin-long-graphs-without-compiling-them-again). Keep per-question routing disabled. The matrix used commit `df82e21` and checked its deployment against the previous pinned report. For an independent build, supply your own first-run reference when following the [transition instructions](../../docs/host-contexts.md#measure-the-cost-of-changing-input-length). The idle tests used `05ccb70`, and the separate long-pair test used `daf2013`.

```bash
for delay in 0 1 10; do
  cases=()
  if [ "$delay" -gt 0 ]; then cases=(--cases alarm refund card-route); fi
  taskset -c 4-7 python benchmark_latency.py --npu-first --require-no-reloads \
    --pattern alternating --plan reports/evaluation-plans/pi-latency-all.json \
    --idle-seconds "$delay" --repeats 5 "${cases[@]}" --output ".work/idle-$delay.json"
done
```

On a CPU-only checkout with the test dependencies, verify the archived files and recompute the summaries.

```bash
(cd reports/transitions-2026-12-12 && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests -p test_transition_report.py
```

The raw files contain [all 36 pairs](transitions-six.json.gz), [continuous requests](idle-0.json.gz), [one-second pauses](idle-1.json.gz) and [ten-second pauses](idle-10.json.gz). They include first-use timings, input fingerprints, ordered samples, native and NPU predictions, and counters. The inputs are historical development cases. See the [full accuracy comparison](../pinned-2026-12-12/#all-nine-historical-suites) for limitations.
