# Short-input graphs on Rubik Pi 3

The six input lengths (64, 192, 256, 384, 768 and 1024) reproduced every answer, probability and token-usage field from the [deployed two-length NPU model](../qualification-2026-10-03/) on all 1,593 historical requests. Both versions used the original Laya decision head. The Pi recorded 3,263 hardware encoder calls and zero CPU encoder fallbacks.

Compared with original FP32 CPU Laya, 15 of 3,263 decisions differed (0.46%). Mean total variation was 0.489% and the maximum was 10.16%. Total variation measures how much probability mass moved between answer options. **424 decisions** changed their selected answer or had total variation of at least 1%. Each of the nine suites and four declared subsets passed the historical suite-average criteria. The individual-answer criterion remains unmet. The [comparison](comparison.json) includes the counts for each suite and the number of calls at each input length.

## Same-board prediction time

Both processes used four PyTorch threads. Each time covers one complete `agent.predict` call on the same Pi. Speedup is the native CPU median divided by the NPU median. The steady run used the board scheduler's default CPU affinity. The alternating run fixed both processes to the four performance cores and retained two accelerator sessions.

| Request | Steady CPU | Steady NPU | Speedup | Largest per-question TV |
| --- | ---: | ---: | ---: | ---: |
| Traditional Chinese alarm | 799.8 ms | 462.1 ms | 1.73× | 0.000% |
| Refund, two questions | 547.6 ms | 303.7 ms | 1.80× | 0.060% |
| Short workflow, five questions | 3685.5 ms | 1844.1 ms | 1.9985× | 1.358% |
| Workflow up to 630 tokens | 16410.9 ms | 9571.4 ms | 1.71× | 4.570% |
| Workflow up to 352 tokens | 8466.9 ms | 4958.3 ms | 1.71× | 1.296% |
| 1024-token action | 6447.3 ms | 3516.7 ms | 1.83× | 0.813% |

When the alarm and refund cases alternated, the alarm took 834.9 ms on CPU and 442.6 ms on NPU (1.89×). The refund took 572.4 ms on CPU and 274.6 ms on NPU (2.08×). The [steady measurements](steady.json.gz) and [alternating measurements](alternating.json.gz) include the first call, individual timings, hardware counters and both sets of outputs. See the [benchmark instructions](../../docs/pi-latency.md) for the request definitions.

## Recompute the result

The [evidence archive](qualification.tar.gz) contains the frozen plan, graph hashes, suite inputs, original CPU references and newly recorded NPU outputs. The [inference source archive](inference-source.tar.gz) contains the exact six Python files used by the board. To check the evidence on Linux or WSL2, run these commands from the repository root in the CPU test environment.

```bash
report=reports/short-input-2026-12-12
(cd "$report" && sha256sum -c SHA256SUMS)
mkdir -p .work/short-input-audit
tar -xzf "$report/qualification.tar.gz" -C .work/short-input-audit
python qualify_one_percent.py audit --output-dir .work/short-input-audit
python "$report/compare.py" reports/qualification-2026-10-03 .work/short-input-audit
```

The input-length recipe and per-length graph hashes are bound to the candidate manifest inside the archive. [Derive and calibrate shorter graphs](../../docs/build-fidelity.md) on your own model installation. The board image, compiled QNN contexts and checkpoint are required to repeat hardware timings.
