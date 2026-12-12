# Nine resident graphs with additional 352- and 640-token lengths

The [two-case comparison](p12-medium-only.json.gz) ran both multi-question requests above 2× on Rubik Pi 3. Neither met the strict per-answer fidelity goal. The ten decisions matched native Laya, but five probability distributions differed by at least 1% total variation (TV). This configuration has not run the full nine-suite qualification.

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
python audit_pinned.py "$d/p12-medium-only.json.gz" --plan reports/evaluation-plans/pi-latency-all.json \
  --cases typed-630 typed-352
```
