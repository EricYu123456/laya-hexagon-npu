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

Both workers waited before each measured prediction, outside the timer. All four answers met the fidelity goal and the NPU returned the same answers and token usage across these three runs. Cells give CPU / NPU median time in milliseconds and the speedup before rounding.

| Pause and routing | Alarm | Refund | Card routing |
| --- | ---: | ---: | ---: |
| [1 s, all lengths](p19-aligned-control.json.gz) | 785 / 463 (1.69×) | 657 / 246 (2.67×) | 865 / 454 (1.91×) |
| [1 s, skip 168](p19-idle-1.json.gz) | 790 / 401 (1.97×) | 638 / 237 (2.69×) | 878 / 431 (2.04×) |
| [10 s, skip 168](p19-idle-10.json.gz) | 755 / 423 (1.78×) | 595 / 252 (2.36×) | 862 / 459 (1.88×) |

Both one-second runs used the same ten compiled graphs. Changing the graph for the 166-token alarm from 168 to 192 cut its median time inside ONNX Runtime from **351.21 to 298.39 ms**. End-to-end time fell by 62.47 ms. Refund and card routing kept their original graphs. Their runtime medians changed by less than 2 ms, but their complete predictions also varied by 9–22 ms. The whole end-to-end difference cannot be assigned to graph length alone.

With 168 skipped, increasing the pause from one to ten seconds changed the median runtime call by less than 2 ms in each case. Total prediction times increased by 16–28 ms. Only refund reached 2× after ten seconds.

### Matched traces before and after the encoder

Two more runs used the same alternating three-request schedule, ten resident graphs and routing past 168. The [encoder trace](../../docs/pi-latency.md#measure-switches-after-idle-periods) was enabled on **both** CPU and NPU workers. The extra timing hooks have a cost. Compare these two runs with each other. All three NPU outputs matched the untraced run exactly.

| Pause | Case | Before encoder (ms) | Encoder (ms) | After encoder (ms) | Total CPU / NPU (ms) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [0 s](p19-trace-0.json.gz) | Alarm | 2.54 | 298.07 | 106.77 | 818 / 410 | 1.996× |
| 0 s | Refund | 2.84 | 148.58 | 94.21 | 553 / 246 | 2.246× |
| 0 s | Card routing | 4.23 | 328.61 | 121.41 | 933 / 455 | 2.054× |
| [1 s](p19-trace-1.json.gz) | Alarm | 5.40 | 303.86 | 103.77 | 787 / 413 | 1.904× |
| 1 s | Refund | 4.07 | 151.24 | 75.98 | 632 / 233 | 2.713× |
| 1 s | Card routing | 5.14 | 333.19 | 109.90 | 889 / 447 | 1.988× |

Each timing column is a separate median of five samples. The three spans describe the NPU worker. The CPU and NPU workers recorded zero major page faults during the 60 timed predictions. Work after the encoder, including the CPU decision layers, accounted for much more time than input processing. It was faster after a one-second pause in these traces. That does not explain the separate ten-second result. QNN logged HTP architecture detection warnings. The requested mode does not prove any particular clock speed. The two runs do not establish a stable 2× result for alarm or card routing.

## Switching across all ten graphs

For the [encoder-only profile](p19-transitions.json.gz) we enabled 168 again. All 100 ordered pairs ran once per shuffled round, including repeats. Startup took 24.75 seconds, with 10.13 seconds spent opening sessions. Ten warmups and 300 timed calls used the NPU with **zero reloads, evictions or CPU fallbacks**. Every output matched the warmup bytes for its destination. Inputs were deterministic token IDs filling each graph. This experiment measures switching and repeatability. Accuracy and end-to-end speed require the separate comparisons to CPU Laya.

| Host graph selection | Calls | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Change length | 270 | 0.02469 ms | 0.02844 ms | 0.07578 ms |
| Repeat length | 30 | 0.02305 ms | 0.02772 ms | 0.06823 ms |

The following medians include selection, input handling, ONNX Runtime, validation and copying. Each destination has 27 samples after a change and only three after a repeat. For example, 1024 → 56 took 80.05 ms and 56 → 56 took 79.44 ms. Timing variation can exceed the difference between those medians.

| Destination | After another length (ms) | After the same length (ms) |
| ---: | ---: | ---: |
| 56 | 80.12 | 79.44 |
| 168 | 356.30 | 357.47 |
| 192 | 302.45 | 302.73 |
| 200 | 335.72 | 338.81 |
| 288 | 484.12 | 486.06 |
| 384 | 666.95 | 665.57 |
| 448 | 817.52 | 823.91 |
| 512 | 1,156.96 | 1,160.18 |
| 768 | 1,592.69 | 1,589.50 |
| 1024 | 2,271.54 | 2,278.30 |

The [length planner](../../docs/pi-latency.md#choose-between-compiled-lengths-on-the-pi) can replay these medians. For the three short request lengths and a budget of four slots, it selects 56, 192, 200 and 1024. Planning from padding alone selects 168 in place of 192. This illustrates why the skip option is useful.

```bash
mkdir -p .work
profile=reports/resident-2026-12-12/p19-transitions.json.gz
python -m npu.profile_buckets --summarize "$profile"
printf '%s\n' '[[166],[51,47],[199]]' > .work/example-ten-lengths.json
python -m npu.plan_buckets .work/example-ten-lengths.json --per-question --max-graphs 4 \
  --candidates 56 168 192 200 288 384 448 512 768 1024 --profile "$profile"
```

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

## HTTP replay

An [isolated HTTP service](p19-http.json.gz) ran revision `ea04705` on localhost with the same nine active lengths. It replayed all ten supplementary requests from the frozen qualification. All 15 answers, token usage and model identifiers matched the standalone NPU results. The service handled transitions from 56 to 1024 and back. Five invalid requests returned HTTP 422 without any NPU work.

After warmup, the number of created sessions stayed at ten, evictions stayed at zero and cumulative session load time did not change. The NPU call counter increased from one to sixteen. There were no CPU encoder fallbacks. Use the [deployment verifier](../../docs/deployment.md) with `--require-no-reloads` to repeat this check. It checks integration and session use. The per-answer fidelity result comes from the full qualification above.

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
for delay in 0 1; do
  python audit_pinned.py "$d/p19-trace-$delay.json.gz" --expect-pinned "$d/p19-mixed.json.gz" \
    --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route --json
done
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
