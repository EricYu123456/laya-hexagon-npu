# Nine resident graphs with additional 352- and 640-token lengths

All seven [mixed requests](p12-mixed.json.gz) ran at least twice as fast as native CPU Laya on Rubik Pi 3. **Four of seven met both goals.** All 20 decisions matched. Six answers in the three five-question cases reached or exceeded 1% total variation (TV), the amount of probability mass that moved between options. This nine-graph configuration has not run the full nine-suite qualification.

## Seven mixed requests

| Request | Native CPU (ms) | NPU (ms) | Speedup | Maximum TV | Meets both |
| --- | ---: | ---: | ---: | ---: | :---: |
| Alarm, 166 tokens | 899 | 379 | 2.37× | <0.001% | Yes |
| Refund, 51 + 47 tokens | 617 | 229 | 2.70× | 0.060% | Yes |
| Card routing, 199 tokens | 1,036 | 442 | 2.34× | 0.281% | Yes |
| Five questions up to 181 tokens | 3,959 | 1,761 | 2.25× | 1.358% | No |
| Five questions up to 630 tokens | 16,673 | 6,727 | 2.48× | 4.574% | No |
| Five questions up to 352 tokens | 8,245 | 3,223 | 2.56× | 1.080% | No |
| Long action, 1024 tokens | 6,422 | 2,428 | 2.64× | 0.810% | Yes |

Both workers used four threads on cores 4–7. Each case had a warmup and five timed predictions, alternating in the same order as the [ten-graph comparison](../resident-2026-12-12/). Speedups divide complete prediction medians before rounding. The NPU ran first and reused its sessions for all 35 timed requests. Startup took 27.36 seconds and is excluded. The job reached its 4 GiB limit with no out-of-memory kill.

Changing from the ten-graph to the nine-graph configuration brought the 630-token case from 8,531 to 6,727 ms and the 352-token case from 3,611 to 3,223 ms. The 630-token case still had 4.574% maximum TV. Inputs above 640 tokens were only sampled at length 1024 in this plan.

## Separate two-case check

The earlier [two-case comparison](p12-medium-only.json.gz) also ran both multi-question requests above 2×. Neither met the strict per-answer fidelity goal. The ten decisions matched native Laya, but five probability distributions differed by at least 1% TV.

| Tokens per question | Graph × calls | CPU (ms) | NPU (ms) | Speedup | Maximum TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 630, 606, 604, 573, 597 | 640 × 5 | 16,188 | 6,719 | 2.41× | 4.574% |
| 295, 331, 352, 303, 330 | 352 × 5 | 8,015 | 3,226 | 2.48× | 1.080% |

Each backend used four threads on cores 4–7, one warmup and three timed repetitions per request in alternating order. NPU ran first. Times include complete predictions and exclude 24.30 seconds of NPU startup. No timed prediction loaded a session. The [memory measurements](cgroup.json) include the filesystem cache. The separate verification and preflight job reached the 4 GiB limit without an out-of-memory kill.

## Configuration

The two groups contain [352, 448, 640 and 1024](wide-pinned-v12/verification.json) and [56, 168, 192, 200 and 288](../arm-2026-12-12/short-pinned-v7/verification.json), in that load order. The first group was compiled under WSL and checked on the board against independently compiled contexts. Its three probes per graph reproduced the reference output bytes. The runtime requested sustained performance. QNN emitted architecture and power configuration warnings during verification. Actual hardware clock speeds were not measured.

The [ten-graph setup](../resident-2026-12-12/#reproduce-the-configuration) documents the remaining flags and first-run check. For this configuration use a merged manifest covering exactly these nine graphs, set `LAYA_NPU_RESIDENT_SESSIONS=9` and point `LAYA_NPU_SHARED_CONTEXT` at the two groups above. Leave `LAYA_NPU_SKIP_BUCKETS=168` enabled. Replacing 768 with 640 reduces padding for the tested 630-token request. A 641–768 token input now needs the 1024 graph. Measure your own length distribution before choosing a configuration.

## Offline check

```bash
d=reports/wide-2026-12-12
(cd "$d" && sha256sum -c SHA256SUMS)
python audit_pinned.py "$d/p12-mixed.json.gz" --plan reports/evaluation-plans/pi-latency-all.json \
  --expect-pinned "$d/p12-medium-only.json.gz"
python audit_pinned.py "$d/p12-medium-only.json.gz" --plan reports/evaluation-plans/pi-latency-all.json \
  --cases typed-630 typed-352
```
