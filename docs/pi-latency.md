# Measure CPU and NPU latency on the same Pi

From the project directory, use the service environment and precompiled NPU contexts:

```bash
source .venv/bin/activate
set -a
source service.env
set +a
source npu/env.sh
python benchmark_latency.py --output .work/steady.json
python benchmark_latency.py --output .work/alternating.json --pattern alternating --npu-first
```

Each command launches two fresh processes, one after the other. The CPU worker loads upstream Laya. The NPU worker loads the configured deployment manifest. Both use four PyTorch CPU threads and one inter-op thread. The timer surrounds a complete `agent.predict` call, including tokenization and the decision heads. HTTP transport and process startup are outside the timer.

For four small single-question requests, add `--plan reports/evaluation-plans/pi-latency-short.json`. These English and Traditional Chinese fixtures cover boolean decisions, a two-option choice, and a one-option choice. The report gives the actual tokenizer lengths.

For a repeated 192 → 64 → 256 → 384 cycle with the six-length model set, use `--pattern alternating --plan reports/evaluation-plans/pi-latency-switch.json`. Compare identical cases with one session, four resident sessions and a [shared context](host-contexts.md#keep-several-input-lengths-in-one-binary). Each prediction reports `session_load_ms`, including any eviction and load time inside the request. Startup loads for shared graphs are included in the NPU worker's `load_seconds`. The `shared_session_load_ns` counters record each wrapper's startup cost in nanoseconds.

The [default plan](../reports/evaluation-plans/pi-latency.json) names exact inputs from the archived suites and the service example. It includes a 1,024-token single question and three five-question CLI requests. Use `--cases alarm refund` to select specific inputs. Edit a copy of the plan to test a different request mix. Paths in the plan are relative to its directory.

* **Steady** warms each case once, then measures it five times consecutively.
* **Alternating** warms the list once, then cycles through it five times in its declared order. Timings include context reloads caused by switching lengths.
* **Speedup** is the native CPU median divided by the NPU median for the same case. The report includes all samples, p90 latency, each case's first invocation, process peak RSS, package versions, temperatures when available, and per-call NPU counters.

The comparison verifies identical input tokens and marker positions, records outputs, and checks that every question ran on the NPU encoder. Add `--require-targets` to return a nonzero exit code if any selected case has less than 2× speedup, at least 1% decision disagreement, or mean total variation of at least 0.01. These gates cover only the named cases. Run the [full fidelity qualification](one-percent-qualification.md) to measure agreement across all nine historical suites.

A fresh process can reuse OS file-cache pages. The first invocation can include a cached QNN session load. The per-call `session_loads` field shows when one occurred. Peak process RSS and the service's 4 GiB cgroup memory peak measure different things.

Use `--require-every-question` when the 1% bound needs to hold for each individual answer. It requires the same decision and total variation strictly below 0.01 on each question, plus at least 2× speedup for each named request. The JSON identifies each question outside that bound and also records confidence and action-probability errors.

For requests that alternate between lengths, set `LAYA_NPU_RESIDENT_SESSIONS=2` to retain two QNN sessions in memory. The default is one. When the next length would exceed the limit, the adapter releases the least recently used session before loading the new one. The disk context cache still applies on a new load. Check `session_creations`, `session_evictions`, and the service cgroup's memory peak with the actual graph sizes and request mix.

The Pi has two CPU core types. Record their placement when comparing runs. On a Rubik Pi 3 where cores 4–7 are the four performance cores, prefix the entire benchmark command with `taskset -c 4-7` to give both workers that affinity. The JSON records the affinity for each backend. Compare absolute CPU and NPU times as well as their ratio when changing the request order.

### Measure switches after idle periods

With the [six pinned graphs](host-contexts.md#pin-long-graphs-without-compiling-them-again), this cycle exercises 192 → 64 → 256 → 192 → 768 → 384 → 1024. To measure the effect of idle periods on the same workload, use a new output path for each run.

```bash
for idle in 0 1 10; do
  taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-all.json --pattern alternating \
    --idle-seconds "$idle" --require-no-reloads --output ".work/cycle-$idle.json"
done
```

Both workers pause before each timed prediction. Warmups run without pauses and the timer excludes the sleep. The reload check fails if any timed prediction creates a session. It is independent of speed and accuracy checks.

For each NPU prediction, `timing_ms` splits elapsed time into session selection (including any reload), input preparation, the ONNX Runtime call, output validation and copying, and the remaining work (`other`). The remainder includes tokenization and the CPU decision head. The runtime call includes input and output transfers. The narrower `session_load_ms` counter overlaps selection and must only be counted once.

For a closer look at pauses, add `--trace-encoder` to both runs and keep the same cases and order. Each worker records the wall time before entering the encoder and after leaving it in `cpu_split_ms`. The first span includes tokenization. The second includes the decision layers and answer formatting. These spans are already included in the prediction time and in the NPU worker's `other`. The timer includes a small amount of overhead from the PyTorch hooks. Compare traced runs with one another.

The optional `page_faults` counts cover the worker process during the prediction, excluding the pause. A minor fault can be resolved without reading a page from storage. A major fault requires I/O. Counts alone cannot identify the file, distinguish CPU clock changes from scheduling delays, or assign a cause to an individual slowdown. The offline audit checks trace coverage, nonnegative counts and the time bounds on both workers, including warmups.

Use `audit_pinned.py --json` with the same input plan and case selection. For a traced run, `encoder_trace` includes median time before, inside and after the encoder, plus total major and minor faults per case for each worker. The summary excludes warmups. Each median is computed independently, so adding them may differ from the median prediction time.

Set `LAYA_NPU_SELECTED_HEAD=1` to evaluate a shorter final step in the FP32 CPU decision head. Laya reads the summary token at position zero and the option markers from the last Transformer layer. This setting computes those query rows while keeping all input keys and values available to attention. Upstream Laya still scores the options and formats its answers. The original full head is the default. Different FP32 kernel reduction orders can change the last digits, so run the fidelity qualification with the same setting. New qualification plans record the head choice, its code hash when enabled, and the resident-session limit.

### Choose lengths before compiling

Start with a representative sample of your own traffic. Record one JSON array per request inside a top-level array. Each number is the length **after tokenization** of one question including its context and markers. Keep repeated requests to preserve their frequency. There is no need to include question text or answers.

```bash
mkdir -p .work
printf '%s\n' '[[51,47],[166],[403,379,377,346,370]]' > .work/lengths.json
python -m npu.plan_buckets .work/lengths.json \
  --candidates 56 168 192 256 352 384 448 640 768 1024 \
  --max-graphs 6 --keep 768 --per-question
```

The example selects **56, 168, 384, 448, 768 and 1024**. The eight questions contain 2,139 tokens. With per-question routing the selected graphs process 2,264 positions, including 125 padding positions. Omit `--per-question` to model the default policy. It needs 381 padding positions on this sample and uses only five slots.

The planner minimizes total processed positions under the graph budget. Each selected length covers the questions longer than its predecessor and no longer than itself. The planner tries each possible preceding length and keeps the least expensive combination for each slot count. It always retains 1024. Use `--keep` for any other required capacity. The candidate lengths describe graphs you can build. A recommendation does not establish HTP compatibility, memory fit, output fidelity or real elapsed time. Verify all four on the Pi. Keep planning inputs separate from qualification data.

### Choose between compiled lengths on the Pi

Padding is a proxy for work. A 168-token graph can take more time on the accelerator than a 192-token graph. To measure this on your own hardware, first pin the verified groups, then run the following commands. Replace the candidate list with your graph lengths. Keep the same cores, power mode and runtime throughout the comparison.

```bash
unset LAYA_NPU_SKIP_BUCKETS
taskset -c 4-7 python -m npu.profile_buckets --rounds 3 --output .work/encoder.json
python -m npu.profile_buckets --summarize .work/encoder.json
python -m npu.plan_buckets .work/lengths.json \
  --candidates 56 168 192 200 288 384 448 512 768 1024 \
  --max-graphs 6 --per-question --profile .work/encoder.json
```

The profiler requires all candidate graphs to be resident. It warms up each graph once, then exercises every ordered pair, including repeats, once per round. Ten graphs and three rounds mean 10 warmups and 300 timed encoder calls. Each destination gets the same synthetic tokens on every visit. The profiler checks that the output bytes match its own warmup across transitions and rejects reloads. This checks repeatability. It does not compare answers to native Laya.

The offline `--summarize` command accepts plain or compressed JSON. It verifies the recorded transitions and counters, then separates the host's selection time from the duration of the entire encoder call. For each destination graph, compare `changed` with `repeated` to hold input length constant. With three rounds each destination has just three repeated samples, so small differences should be treated cautiously.

The profile records the selection and ONNX Runtime times inside each encoder call. The planner uses the median **whole encoder time** for each length, including input preparation and output copying. Its estimate adds those medians over the sample. It excludes startup, tokenization and the decision head, and assumes the same cost regardless of the preceding graph or actual padding. The optimum for a small sample can omit graphs used by other traffic. Do not apply the planner's output automatically.

For example, if 168 is consistently slower than 192 on the same inputs, try the following comparison in separate processes. The two runs retain the same shared weights and memory requirement. The second still loads 168, then sends inputs that would use it to 192. A skipped length must exist in the manifest and cannot be the largest one.

```bash
for skip in '' 168; do
  LAYA_NPU_SKIP_BUCKETS="$skip" taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route \
    --idle-seconds 1 --npu-first --pattern alternating --repeats 5 --require-no-reloads \
    --output ".work/route-${skip:-all}.json"
done
```

Measure full predictions against the same-board CPU baseline. Changing the selected length can change probabilities. Freeze the chosen routing configuration before running a new [fidelity qualification](one-percent-qualification.md).

### Different lengths within one request

By default, all questions in a request use the smallest graph that fits the longest question. For example, lengths 403, 379, 377, 346 and 370 all use a 768-token graph in the six-length setup. With `LAYA_NPU_PER_QUESTION=1`, only the first question uses 768. The other four use 384. Laya receives the same padded output layout in the original question order.

This option requires every graph to be pinned at startup to prevent mid-request session reloads. After the [six-graph setup](host-contexts.md#pin-long-graphs-without-compiling-them-again), compare both policies on three mixed requests from the development subset.

```bash
for policy in 0 1; do
  LAYA_NPU_PER_QUESTION="$policy" taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-mixed-questions.json \
    --pattern alternating --require-no-reloads --output ".work/questions-$policy.json"
done
```

Shorter graphs can change the numerical result. Set the same policy when preparing a [new qualification](one-percent-qualification.md). Its frozen plan includes the policy and the verified context receipts. The audit checks the per-request bucket counts, session creations and evictions against the selected policy.

### Check an archived resident run on a laptop

Python and NumPy are sufficient to recompute a pinned comparison. You can run this example from the repository root without downloading weights or loading QNN.

```bash
python audit_pinned.py reports/transitions-2026-12-12/transitions-six.json.gz \
  --plan reports/evaluation-plans/pi-latency-transitions.json \
  --expect-pinned reports/pinned-2026-12-12/six-mixed-v4.json.gz
```

Supply the original `--cases` selection if the run used only part of its plan. The audit checks the schedule, pauses, individual samples, token agreement, graph calls, session counters, CPU affinity, timing breakdowns when present and transition matrix. It recomputes median speedups and per-answer probability differences. The optional reference can use a different input plan. It must identify the same pinned graphs, verification receipts and runtime settings.

Add `--json` for a machine-readable summary. It separates startup from prediction and shows graph selection times after a change and after a repeat. The comparison includes only single-call destinations with stage timing and a known preceding graph. If the previous request used several graphs, aggregate counts cannot establish which one ran last. Excluded requests still count toward the speed and accuracy targets.

Exit code 0 means the records are internally consistent. Add `--require-every-question` to return 1 if any case misses 2× or any answer changes decision or reaches 1% total variation. The example above has three misses. A malformed or inconsistent report exits with code 2. The check assumes trusted raw inputs and timings. It cannot authenticate the device or measure a new deployment.
