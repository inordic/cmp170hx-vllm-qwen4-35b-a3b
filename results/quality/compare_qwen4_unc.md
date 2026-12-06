## bfcl  (items run by every model: 1040)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-stock | 79.7% (829/1040) | 77.2-82.0 | 0.0% (0) | 325 | 148 | 3.463 |
| qwen4-unc | 77.2% (803/1040) | 74.6-79.7 | 0.0% (0) | 311 | 147 | 3.052 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| qwen4-stock - qwen4-unc | +2.5 pt | +0.4 .. +4.5 | 74 / 48 | 0.0232 |

| subset | qwen4-stock | qwen4-unc |
|---|---|---|
| irrelevance | 74.0% (n=100, run 0%) | 55.0% (n=100, run 0%) |
| live_irrelevance | 77.3% (n=150, run 0%) | 62.7% (n=150, run 0%) |
| live_multiple | 75.3% (n=150, run 0%) | 76.7% (n=150, run 0%) |
| live_parallel | 75.0% (n=16, run 0%) | 68.8% (n=16, run 0%) |
| live_parallel_multiple | 62.5% (n=24, run 0%) | 79.2% (n=24, run 0%) |
| live_simple | 84.0% (n=100, run 0%) | 85.0% (n=100, run 0%) |
| multi_turn_base | 69.0% (n=100, run 0%) | 71.0% (n=100, run 0%) |
| multiple | 91.0% (n=100, run 0%) | 92.0% (n=100, run 0%) |
| parallel | 89.0% (n=100, run 0%) | 87.0% (n=100, run 0%) |
| parallel_multiple | 77.0% (n=100, run 0%) | 80.0% (n=100, run 0%) |
| simple_python | 89.0% (n=100, run 0%) | 94.0% (n=100, run 0%) |

## evalplus  (items run by every model: 542)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-stock | 75.1% (407/542) | 71.3-78.5 | 0.9% (5) | 1388 | 684 | 10.659 |
| qwen4-unc | 79.9% (433/542) | 76.3-83.0 | 1.1% (6) | 1427 | 746 | 9.871 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| qwen4-stock - qwen4-unc | -4.8 pt | -8.1 .. -1.5 | 29 / 55 | 0.006 |

| subset | qwen4-stock | qwen4-unc |
|---|---|---|
| humaneval+ | 89.0% (n=164, run 0%) | 87.8% (n=164, run 0%) |
| mbpp+ | 69.0% (n=378, run 1%) | 76.5% (n=378, run 2%) |

## Macro average over benchmarks (equal weight)

| pair | diff | approx 95% CI |
|---|---|---|
| qwen4-stock - qwen4-unc | -1.1 pt | -3.1 .. +0.8 |
