# Six resident QNN graphs on Rubik Pi 3

**All 35 timed predictions reused graphs loaded at startup.** The NPU process created six sessions and evicted none. All seven inputs produced the same answers, probabilities and token usage as the corresponding selected-head NPU runs in the [earlier tests](../switch-2026-12-12/). Three of the seven inputs met both targets against native CPU Laya.

| Request | Longest input | Native CPU | NPU | Speedup | Largest TV | Both targets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Alarm | 166 | 887 ms | 382 ms | 2.32× | 0.00% | Yes |
| Refund | 51 | 605 ms | 257 ms | 2.35× | 0.06% | Yes |
| Card routing | 199 | 1012 ms | 542 ms | 1.87× | 0.28% | No |
| Five questions | 181 | 3900 ms | 1717 ms | 2.27× | 1.36% | No |
| Five questions | 630 | 16432 ms | 8862 ms | 1.85× | 4.57% | No |
| Five questions | 352 | 8122 ms | 3753 ms | 2.16× | 1.30% | No |
| Long action | 1024 | 6318 ms | 2585 ms | 2.44× | 0.81% | Yes |

Times are medians of five complete `agent.predict` calls per input after a warmup cycle. Each cycle includes 20 individual questions. All decisions matched native Laya, but six questions had total variation (TV) of at least 1%. TV measures how much probability mass would have to move to match the original answer distribution. Passing requires a matching decision and strictly less than 1% TV on **each question**, plus at least 2× CPU speedup per request.

## All nine historical suites

The [hardware qualification](qualification.tar.gz) covers 1,593 requests and 3,263 questions using the same runtime settings. Each suite ran in a new process. All nine processes loaded six sessions and recorded zero evictions and zero CPU encoder fallbacks. The qualification job reached the 4 GiB cgroup limit without an out-of-memory kill.

Against native Laya, **15 decisions differed**. Mean TV was 0.4891% and the largest TV was 10.16%. Each suite and required subset passed the original 1% tests for decision mismatch rate and mean TV. **424 questions** failed the stronger requirement of a matching decision and TV strictly below 1%. These historical cases have been used in development and cannot establish performance on unseen data.

Only five of the 1,593 responses differed from the previously deployed NPU results. All changes were numeric, with a maximum absolute change of 0.0001 in an output field. The [comparison by suite](comparison.json) shows the counts against both baselines. To recompute the published results in a Linux CPU test environment, start at the repository root.

```bash
report=reports/pinned-2026-12-12
(cd "$report" && sha256sum -c SHA256SUMS)
out=$(mktemp -d)
tar -xzf "$report/qualification.tar.gz" -C "$out"
python qualify_one_percent.py audit --output-dir "$out"
python reports/short-input-2026-12-12/compare.py reports/qualification-2026-10-03 "$out"
```

The frozen plan contains hashes of the ten source files used for inference and validation. All match commit `daf2013`.

## What the switch costs

The NPU agent took 23.32 seconds to load, including graph verification and session initialization. The four short sessions together took 2.16 seconds to open. The two long sessions took 2.18 and 2.89 seconds. All 42 calls including warmup recorded zero new session loads. Normal session lookup and encoder execution remain part of the measured call time.

The [benchmark memory peak](cgroup.json) was 2.13 GiB under a 4 GiB limit. Separately, the one-time binary extraction and verification reached the 4 GiB limit and completed without an out-of-memory kill. Both figures include memory charged for file cache. Startup and first use can vary with storage and OS cache state.

## Reproduction

Use the [six-length candidate](../short-input-2026-12-12/) and [prepare the resident graphs](../../docs/host-contexts.md#pin-long-graphs-without-compiling-them-again). Enable the mapped checkpoint and selected final queries. Leave per-question routing disabled. Both workers use cores 4–7 with four CPU threads. The NPU worker runs first.

```bash
taskset -c 4-7 python benchmark_latency.py --npu-first --repeats 5 \
  --plan reports/evaluation-plans/pi-latency-all.json --pattern alternating \
  --require-no-reloads --output .work/pinned.json
```

The [raw report](six-mixed-v4.json.gz) was measured with the runtime and harness in commit `daf2013`. The portable plan uses relative paths to the same fixtures. The [short group](../switch-2026-12-12/verification.json) shares its weights. The [768](split-768/verification.json) and [1024](split-1024/verification.json) graphs each use a separate binary extracted from an existing native context. Verification compared three encoder outputs per graph to independent sessions in a separate process. See [checksums](SHA256SUMS) for the evidence files. The benchmark covers a fixed set of requests. It cannot establish a per-answer accuracy bound on other inputs.
