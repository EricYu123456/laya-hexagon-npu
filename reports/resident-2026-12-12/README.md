# Ten resident graphs on Rubik Pi 3

Four of seven [mixed requests](p19-mixed.json.gz) achieved both goals. A request must run at least twice as fast as native CPU Laya, keep every decision and stay strictly below 1% total variation (TV) for **each** answer. TV is the fraction of probability mass that moved between options. All 20 decisions matched. Six answers in three multi-question requests exceeded the TV limit. The slowest request used the 768-token graph five times.

## Alternating input lengths

| Request | Graph × calls | Native CPU (ms) | NPU (ms) | Speedup | Max TV | Meets both |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Alarm | 192 × 1 | 874 | 373 | 2.34× | <0.001% | Yes |
| Refund | 56 × 2 | 583 | 230 | 2.53× | 0.060% | Yes |
| Card routing | 200 × 1 | 1,011 | 442 | 2.29× | 0.281% | Yes |
| Five questions | 192 × 5 | 3,910 | 1,732 | 2.26× | 1.358% | No |
| Five questions up to 630 tokens | 768 × 5 | 16,476 | 8,531 | 1.93× | 4.574% | No |
| Five questions up to 352 tokens | 384 × 5 | 8,144 | 3,611 | 2.26× | 1.290% | No |
| Long action | 1024 × 1 | 6,347 | 2,467 | 2.57× | 0.810% | Yes |

Both workers ran on the same board on cores 4–7, with four threads, NPU first, one warmup and five timed predictions per case in alternating order. Each speedup divides the native CPU median by the NPU median before rounding. These times include tokenization, the encoder and CPU decision layers. Startup and HTTP handling are excluded.

The NPU worker opened ten sessions in 10.43 seconds during its **25.16-second** startup. There were zero reloads in 35 timed predictions. For 15 changes ending in one encoder call, median selection took 0.0116 ms (p95 0.0167 ms). The other 20 requests made several calls. For the 630-token case, the median combined time inside ONNX Runtime was 7,996 ms. Further reductions in session selection time would have little effect on that case.

## Short inputs and questions of different lengths

The [four short cases](p19-tiny.json.gz) all passed. The [mixed-question cases](p19-varied.json.gz) each used two resident graphs within one prediction. All three exceeded 2× but two had answers with TV above 1%. These runs used the same settings as the seven-case run, with five samples per case.

| Request | Tokens per question | CPU / NPU (ms) | Speedup | Max TV |
| --- | --- | ---: | ---: | ---: |
| English | 36 | 362 / 142 | 2.54× | <0.001% |
| Chinese | 38 | 371 / 143 | 2.60× | 0.550% |
| Choice | 30 | 350 / 140 | 2.50× | 0.220% |
| Single option | 16 | 341 / 136 | 2.51× | <0.001% |
| Trace review | 186, 155, 189, 205, 192 | 4,503 / 1,849 | 2.44× | 1.350% |
| Customer, shorter | 403, 379, 377, 346, 370 | 9,720 / 3,738 | 2.60× | 0.650% |
| Customer, longer | 416, 392, 390, 359, 383 | 10,136 / 4,059 | 2.50× | 1.460% |

The longer customer request used the 448 graph three times and 384 twice. The [earlier six-graph configuration](../routing-2026-12-12/) used 768 for the three larger questions and took 6,702 ms on the NPU. Multiple runtime settings changed, so the 2,643 ms reduction cannot be attributed to one change alone.

The [nine fixed samples](p19-suites.json.gz) include one request from each historical suite. With three repetitions per case, all ran at 2.21–3.23× native speed. Seven met the strict fidelity goal. The long-input and Traditional Chinese MASSIVE examples had maximum TV of 1.02% and 1.82%. This timing sample does not measure speed across all 1,593 requests.

## Short requests after a pause

With [one second of idle time](p19-idle-1.json.gz) before each timed prediction, alarm ran in 401 ms versus 790 ms on CPU (1.97×), refund in 237 versus 638 ms (2.69×) and card routing in 431 versus 878 ms (2.04×). All four answers met the fidelity goal. The wait was outside the timer. This shorter plan changes the preceding requests, so the mixed run above is not a matched zero-delay control.

## All 3,263 historical answers

The [nine suites](qualification.tar.gz) each passed the original average-based thresholds. The stricter per-answer check **failed**. There were 14 different decisions and 416 answers with TV of at least 1%. Eight answers had both issues, giving **422 distinct failures**. The [recomputed mean](comparison.json) was 0.4891%, the 95th percentile was 1.5477% and the maximum was 10.15%. These are historical regression results. They cannot establish a per-answer guarantee on new traffic.

| Actual question length | Answers | Decisions different from CPU | Missed either fidelity goal | Maximum TV |
| --- | ---: | ---: | ---: | ---: |
| 1–64 | 19 | 0 | 0 | 0.87% |
| 65–192 | 1,619 | 4 | 235 | 7.15% |
| 193–384 | 1,138 | 9 | 131 | 10.15% |
| 385–768 | 403 | 1 | 49 | 6.34% |
| 769–1024 | 84 | 0 | 7 | 5.50% |

The [paired comparison](paired.json) uses the same CPU references and input tokens as the [six-graph configuration](../pinned-2026-12-12/). Two answers newly passed and none newly failed. Comparing the two NPU variants directly, one decision changed and the maximum TV between them was 0.0273%. Adding lengths and changing the decision layer made little difference to the large errors relative to native CPU Laya.

All 1,593 requests used the NPU encoder. Every suite began in a fresh process, created ten sessions and evicted none. The 168-token graph received zero calls. The remaining nine graphs all handled real questions.

## Reproduce the configuration

Use the [verified group workflow](../../docs/host-contexts.md), [Arm build](../../docs/arm-head.md) and [same-board benchmark](../../docs/pi-latency.md). These measurements used revision `4e6b050`. The three groups in load order were [768 and 1024](../transitions-2026-12-12/shared-long-v3/verification.json), [384, 448 and 512](extra-pinned-v9/verification.json), and [56, 168, 192, 200 and 288](../arm-2026-12-12/short-pinned-v7/verification.json). Only verification records and measurements are included. Build the graphs and contexts locally and set the paths below to your own files.

```bash
source npu/env.sh
export LAYA_NPU_MANIFEST="$PWD/.work/ten/manifest.json"
export LAYA_NPU_SHARED_CONTEXT="$PWD/.work/shared-long-v3:$PWD/.work/extra-pinned-v9:$PWD/.work/short-pinned-v7"
export LAYA_NPU_RESIDENT_SESSIONS=10 LAYA_NPU_CONTEXT_CACHE=1
export LAYA_NPU_SUSTAINED=1 LAYA_NPU_PER_QUESTION=1 LAYA_NPU_MAPPED_CHECKPOINT=1
export LAYA_NPU_SELECTED_HEAD=1 LAYA_NPU_ARM_HEAD=1 LAYA_NPU_SKIP_BUCKETS=168
python -m npu.doctor --require-cached
taskset -c 4-7 python benchmark_latency.py --plan reports/evaluation-plans/pi-latency-all.json \
  --pattern alternating --npu-first --repeats 5 --require-no-reloads --output .work/ten-mixed.json
```

The [memory counters](cgroup.json) include filesystem cache. Some jobs reached the 4 GiB limit without an out-of-memory kill. A separate 12-graph attempt failed during QNN memory allocation. Starting with the largest shared binary worked for this ten-graph configuration. Memory fit depends on the board and the groups. Skipping 168 changes routing while retaining the session and its memory.

## Audit the archive on a CPU

```bash
d=reports/resident-2026-12-12
(cd "$d" && sha256sum -c SHA256SUMS)
python audit_pinned.py "$d/p19-mixed.json.gz" --plan reports/evaluation-plans/pi-latency-all.json
python audit_pinned.py "$d/p19-idle-1.json.gz" --plan reports/evaluation-plans/pi-latency-all.json \
  --cases alarm refund card-route
for item in tiny:short varied:mixed-questions suites:suites; do
  python audit_pinned.py "$d/p19-${item%:*}.json.gz" --expect-pinned "$d/p19-mixed.json.gz" \
    --plan "reports/evaluation-plans/pi-latency-${item#*:}.json"
done
python -m unittest discover -s tests -p test_resident_report.py
```

To repeat the qualification check, extract the evidence in a fresh directory. The second audit is expected to exit nonzero with 422 failures. The normal audit checks each suite's mean TV and decision mismatch rate.

```bash
q=$(mktemp -d)
tar -xzf reports/resident-2026-12-12/qualification.tar.gz -C "$q"
python qualify_one_percent.py audit --output-dir "$q"
python qualify_one_percent.py audit --output-dir "$q" --require-every-question
```
