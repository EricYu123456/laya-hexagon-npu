# Short requests after idle periods on Rubik Pi 3

After a one-second pause, requesting sustained performance reduced median NPU time by **7 ms for alarm, 26 ms for refund and 35 ms for card routing**. Sending requests continuously showed no consistent improvement. The default remains `burst`. The sustained setting does not guarantee a particular clock rate. Power draw and battery life were not measured.

All five runs used the [six pinned graphs](../pinned-2026-12-12/), the same shared short group and the same two independent long binaries. The three requests used the 192, 64 and 256 graphs in that order. Refund contains two questions. All four NPU answers matched the previous NPU outputs exactly and agreed with native CPU decisions. The largest probability difference was **0.28% TV**. Only refund reached 2× across all pauses.

| Pause | QNN request | Alarm | Refund | Card routing |
| --- | --- | ---: | ---: | ---: |
| 0 s | [Burst](power-0-0.json.gz) | 831 / 419 (1.98×) | 560 / 265 (2.11×) | 960 / 549 (1.75×) |
| 0 s | [Sustained](power-1-0.json.gz) | 812 / 417 (1.95×) | 564 / 270 (2.09×) | 942 / 550 (1.71×) |
| 1 s | [Burst](power-0-1.json.gz) | 793 / 441 (1.80×) | 639 / 299 (2.14×) | 870 / 598 (1.46×) |
| 1 s | [Sustained](power-1-1.json.gz) | 794 / 435 (1.83×) | 677 / 273 (2.48×) | 885 / 563 (1.57×) |
| 10 s | [Sustained](power-1-10.json.gz) | 811 / 430 (1.89×) | 673 / 274 (2.46×) | 882 / 566 (1.56×) |

Each cell gives original CPU / NPU median prediction time in milliseconds, then the ratio before rounding. Every pair comes from the same run on cores 4–7 with four threads. Both workers used one warmup and five timed samples per request. Both waited before each timed request, outside the timer. The [earlier ten-second burst measurements](../transitions-2026-12-12/#requests-separated-by-idle-time) used a different attention mask implementation. Treat those as background measurements. Only the zero- and one-second pairs here test the two modes on the same code.

## Where the time went

Across the sustained runs the median time inside ONNX Runtime ranged from 290 to 293 ms for alarm, 154 to 155 ms for refund and 410 to 412 ms for card routing. In the one-second burst run the corresponding medians were 310, 172 and 450 ms. Median session selection took less than 0.012 ms for every case. All 75 timed requests had zero reloads. The [memory counters](cgroup.json) show a maximum of 3.62 GiB including file cache across the five jobs. No job hit the 4 GiB limit.

QNN logged an HTP architecture warning in both modes. It also logged a power configuration warning for burst. We did not read the device clocks. Timing variation between runs and other work on the board can affect these small samples.

## Reproduce

Use the [six-session configuration](../../docs/host-contexts.md#pin-long-graphs-without-compiling-them-again) with mapped checkpoint and selected FP32 head enabled. Code revision `ec98835` ran these five trials in the order below, with NPU measured first. Start with fresh output paths.

```bash
for pair in 0-1 1-1 1-0 0-0 1-10; do
  LAYA_NPU_PER_QUESTION=0 LAYA_NPU_SUSTAINED="${pair%-*}" taskset -c 4-7 \
    python benchmark_latency.py --plan reports/evaluation-plans/pi-latency-all.json \
    --pattern alternating --cases alarm refund card-route --require-no-reloads \
    --npu-first --idle-seconds "${pair#*-}" --repeats 5 --output ".work/power-$pair.json"
done
```

To check the archived files on a computer with Python and NumPy, run these commands from the repository root.

```bash
(cd reports/power-2026-12-12 && sha256sum -c SHA256SUMS)
python audit_pinned.py reports/power-2026-12-12/power-1-10.json.gz \
  --plan reports/evaluation-plans/pi-latency-all.json --cases alarm refund card-route \
  --expect-pinned reports/power-2026-12-12/power-1-0.json.gz
python -m unittest discover -s tests -p test_power_report.py
```
