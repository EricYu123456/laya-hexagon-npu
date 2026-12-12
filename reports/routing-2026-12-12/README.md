# Using the smallest resident graph for each question

The NPU encoder runs one question at a time. In a batch of five, the default sends all five through a graph large enough for the longest input. Setting `LAYA_NPU_PER_QUESTION=1` chooses the smallest resident graph that fits each row. The decision head still receives the original padded batch, in order. This requires verified contexts for every length.

**All 15 questions produced identical answers, probabilities and token counts across the two NPU runs.** Both runs used the [six pinned graphs](../pinned-2026-12-12/), four CPU threads on cores 4–7, the mapped checkpoint, the selected FP32 head and zero CPU encoder fallbacks. Each run opened six sessions and recorded zero evictions or reloads.

| Five-question request | Default graph counts | Per-question counts | Default NPU | Per-question NPU | Reduction | Native CPU¹ | Speedup¹ | Max TV |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tracing | 5 × 256 | 4 × 192, 1 × 256 | 2323 ms | 1851 ms | 20.3% | 4520 ms | 2.44× | 1.35% |
| Customer, shorter | 5 × 768 | 4 × 384, 1 × 768 | 8415 ms | 4800 ms | 43.0% | 9828 ms | 2.05× | 0.65% |
| Customer, longer | 5 × 768 | 2 × 384, 3 × 768 | 8453 ms | 6702 ms | 20.7% | 10162 ms | 1.52× | 1.45% |

¹ Each run timed the original CPU implementation separately. The table uses the paired CPU medians from the per-question run. The [default run](per-question-0.json.gz) measured CPU medians of 4428, 9528 and 10055 ms, respectively. Reduction compares the two NPU medians. All values cover complete predictions after warmup, with five timed repetitions in alternating order.

The [per-question run](per-question-1.json.gz) matched every CPU decision. Three questions had total variation (TV) of at least 1%. Only the shorter customer case met both the strict per-question target and 2× acceleration. These three development cases were selected for mixed input lengths. They do not estimate the frequency of such savings in other workloads.

## HTTP check

An isolated local FastAPI instance ran the [supplementary probes](../qualification-2026-10-03/supplementary-development-suite.json) after service warmup. It returned HTTP 200 for ten valid requests. All 15 questions matched the [standalone NPU run](per-question-npu.json.gz), including answers and usage. The [HTTP log](service-per-question.json.gz) also records five HTTP 422 responses with no NPU calls for invalid inputs. The test exercised short and long requests and confirmed both directions of the transition. The HTTP check compares integration behavior. The strict CPU comparison above is a separate test.

The [cgroup counters](cgroup.json) include file cache. The standalone probe process reached its 4 GiB limit. The HTTP service check peaked at 3.04 GiB. Neither job had an out-of-memory kill. Each timed benchmark ran in its own memory group. A separate suite benchmark ran after the per-question run in a different group.

## Reproduction

The timing harness and runtime are from commit `d3b8eba`. Prepare [all six graphs](../../docs/host-contexts.md#pin-long-graphs-without-compiling-them-again), use the default HTP performance setting, and run the following on the Pi.

```bash
for mode in 0 1; do
  LAYA_NPU_PER_QUESTION="$mode" taskset -c 4-7 python benchmark_latency.py \
    --plan reports/evaluation-plans/pi-latency-mixed-questions.json \
    --pattern alternating --npu-first --repeats 5 --require-no-reloads \
    --output ".work/per-question-$mode.json"
done
```

For the HTTP test, use the same graph settings with per-question routing enabled. Run `benchmark_probes.py` first with the supplementary suite and its CPU reference. Supply the resulting JSON to `verify_service.py --expected-npu` against an isolated service with the same settings.

To verify the published evidence without an NPU, run these commands from the repository root.

```bash
(cd reports/routing-2026-12-12 && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests -p test_routing_report.py
```
