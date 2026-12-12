# Six resident graphs with bounded residual ranges

On the Rubik Pi 3, reducing the quantization range before LayerNorm helped some requests and worsened others. For example, the largest probability difference on `typed-630` fell from **4.57% to 1.65%**, while on the sampled Traditional Chinese request it rose from **1.82% to 2.34%**. Both remain outside the strict target. These graphs are experimental.

For each token the encoder divides all feature groups by a common maximum magnitude, floored at one. The values entering normalization are therefore between −1 and 1 in real arithmetic. The [range transform](../../npu/bound_residuals.py) uses this interval for the four scaled feature groups and their concatenation at each of 88 joins. This aligns their quantization steps. It can also reduce precision in a group whose original values occupied a narrower interval.

## Matched speed and accuracy

Each CPU and NPU worker ran on cores 4–7 with four threads. The times measure the full prediction after warmup. All decisions in both timing plans matched the original Laya CPU. Speedup is the ratio of per-case median times before rounding. TV means total variation, the fraction of probability mass that would need to move between options to match the original distribution. A case must reach at least 2× and every question must keep its decision with TV strictly below 1%.

The [seven requests](six-mixed-v5.json.gz) used five alternating repetitions and six sessions pinned at startup. There were 35 timed predictions, zero session loads during prediction and zero CPU encoder fallbacks. Three requests met both targets. For comparison, the [original six graphs](../pinned-2026-12-12/) also passed three.

| Request | Native CPU | Bounded NPU | Speedup | Largest TV | Both targets |
| --- | ---: | ---: | ---: | ---: | --- |
| Alarm | 905 ms | 392 ms | 2.31× | 0.02% | Yes |
| Refund | 615 ms | 257 ms | 2.39× | 0.05% | Yes |
| Card routing | 1,036 ms | 542 ms | 1.91× | 0.44% | No |
| Five short questions | 3,938 ms | 1,706 ms | 2.31× | 1.40% | No |
| Five questions up to 630 tokens | 17,108 ms | 8,874 ms | 1.93× | 1.65% | No |
| Five questions up to 352 tokens | 8,376 ms | 3,682 ms | 2.27× | 1.34% | No |
| Long action | 6,546 ms | 2,605 ms | 2.51× | 0.95% | Yes |

### One additional request from each historical suite

We also ran a [separate input plan](../evaluation-plans/pi-latency-suites.json) with three alternating repetitions per case. The [original run](suites-original.json.gz) and the [bounded run](suites-bound.json.gz) each checked their resident settings against their own seven-request report. All 18 case measurements exceeded 2× with zero reloads. Seven of nine requests met both targets under each configuration. The same two requests exceeded the TV limit. One example per suite gives a timing sample only.

| Suite | Original speedup | Bounded speedup | Original largest TV | Bounded largest TV |
| --- | ---: | ---: | ---: | ---: |
| Banking77 | 2.44× | 2.39× | 0.00% | 0.00% |
| CLINC150 | 2.26× | 2.21× | 0.00% | 0.00% |
| Legacy | 2.85× | 2.90× | 0.05% | 0.03% |
| Long input | 2.50× | 2.42× | 1.02% | 1.20% |
| MASSIVE en-US | 2.15× | 2.11× | 0.00% | 0.00% |
| MASSIVE zh-CN | 2.20× | 2.18× | 0.06% | 0.04% |
| MASSIVE zh-TW | 2.19× | 2.19× | 1.82% | 2.34% |
| Supplementary development | 2.77× | 2.87× | 0.87% | 0.79% |
| Typed decisions | 2.21× | 2.19× | 0.78% | 0.84% |

## All 3,263 historical questions

The [qualification archive](qualification.tar.gz) covers 1,593 requests in nine historical suites. These are regression checks on known data. They do not establish accuracy on new traffic. The ordinary per-suite mean TV and mismatch gates passed. The stricter per-question gate failed, even though every NPU encoder call ran on HTP.

| Compared with the same native CPU answers | [Original resident graphs](../pinned-2026-12-12/) | [Bounded resident graphs](comparison.json) |
| --- | ---: | ---: |
| Decisions different from CPU | 15 | 19 |
| Questions with a different decision or TV ≥ 1% | 424 | 404 |
| Mean TV | 0.4891% | 0.4815% |
| 95th percentile TV | 1.5492% | 1.5302% |
| Maximum TV | 10.16% | 10.43% |

The [paired comparison](paired.json) found **98 newly passing questions, 78 newly failing and 326 failing on both versions**. For the 1,619 questions containing 65–192 tokens, the number outside the limit decreased from 236 to 221. For the 84 questions above 768 tokens it increased from 7 to 9. These counts use the actual question length. The graph still had to fit the longest question in each request. The increase in decision mismatches and worst-case TV is why this experiment remains optional.

## Deployment and audit

Both runs used a memory-mapped checkpoint, selected final FP32 queries and one graph per request length. The original comparison pinned two separate long binaries. The bounded version shared weights in two groups. The Pi verified three encoder probes per length against independently compiled contexts. The [short group](shared-bound-4/verification.json) used native references at 64 and 192, and host-built references at 256 and 384. The [long group](shared-bound-long/verification.json) used host-built references at 768 and 1024. All references and shared binaries ran on HTP. The [memory counters](cgroup.json) include file cache.

Follow the [build guide](../../docs/build-fidelity.md) and [host context instructions](../../docs/host-contexts.md). The frozen manifests identify an early development helper that produced the same bounded graph transformation. Use the published module for new builds. Keep per-question routing, sustained mode and the optional Arm head off when reproducing this configuration.

```bash
(cd reports/bounded-2026-12-12 && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests -p test_bounded_report.py
python reports/compare_answers.py reports/pinned-2026-12-12/qualification.tar.gz \
  reports/bounded-2026-12-12/qualification.tar.gz
python audit_pinned.py reports/bounded-2026-12-12/suites-bound.json.gz \
  --plan reports/evaluation-plans/pi-latency-suites.json \
  --expect-pinned reports/bounded-2026-12-12/six-mixed-v5.json.gz
```

To rerun the historical audit on a trusted copy of the archive, extract it into an empty directory. The last command below intentionally exits with code 1 because of the 404 misses.

```bash
mkdir -p .work/bounded-audit
tar -xzf reports/bounded-2026-12-12/qualification.tar.gz -C .work/bounded-audit
python qualify_one_percent.py audit --output-dir .work/bounded-audit
python qualify_one_percent.py audit --output-dir .work/bounded-audit --require-every-question
```
