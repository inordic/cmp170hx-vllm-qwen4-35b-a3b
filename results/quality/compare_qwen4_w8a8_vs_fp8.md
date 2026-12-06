## evalplus  (items run by every model: 542)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-w8a8-high | 75.1% (407/542) | 71.3-78.5 | 0.9% (5) | 1388 | 684 | 10.659 |
| qwen4-w8a8-xhigh | 76.2% (413/542) | 72.4-79.6 | 1.7% (9) | 1562 | 832 | 10.994 |
| qwen4-fp8-high | 75.1% (407/542) | 71.3-78.5 | 0.7% (4) | 1411 | 723 | 9.238 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| qwen4-w8a8-high - qwen4-w8a8-xhigh | -1.1 pt | -3.9 .. +1.7 | 28 / 34 | 0.5258 |
| qwen4-w8a8-high - qwen4-fp8-high | +0.0 pt | -2.9 .. +2.9 | 34 / 34 | 1.0 |
| qwen4-w8a8-xhigh - qwen4-fp8-high | +1.1 pt | -2.0 .. +4.2 | 39 / 33 | 0.556 |

| subset | qwen4-w8a8-high | qwen4-w8a8-xhigh | qwen4-fp8-high |
|---|---|---|---|
| humaneval+ | 89.0% (n=164, run 0%) | 89.0% (n=164, run 1%) | 87.8% (n=164, run 1%) |
| mbpp+ | 69.0% (n=378, run 1%) | 70.6% (n=378, run 2%) | 69.6% (n=378, run 1%) |

