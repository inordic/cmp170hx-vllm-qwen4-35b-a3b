## bfcl  (items run by every model: 1040)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| stock-1205 | 79.7% (829/1040) | 77.2-82.0 | 0.0% (0) | 325 | 148 | 3.463 |
| unc | 77.2% (803/1040) | 74.6-79.7 | 0.0% (0) | 311 | 147 | 3.052 |
| stock-now | 82.2% (855/1040) | 79.8-84.4 | 0.0% (0) | 341 | 155 | 3.061 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| stock-1205 - unc | +2.5 pt | +0.4 .. +4.5 | 74 / 48 | 0.0232 |
| stock-1205 - stock-now | -2.5 pt | -4.4 .. -0.6 | 38 / 64 | 0.0129 |
| unc - stock-now | -5.0 pt | -7.1 .. -2.9 | 41 / 93 | 0.0 |

| subset | stock-1205 | unc | stock-now |
|---|---|---|---|
| irrelevance | 74.0% (n=100, run 0%) | 55.0% (n=100, run 0%) | 87.0% (n=100, run 0%) |
| live_irrelevance | 77.3% (n=150, run 0%) | 62.7% (n=150, run 0%) | 83.3% (n=150, run 0%) |
| live_multiple | 75.3% (n=150, run 0%) | 76.7% (n=150, run 0%) | 75.3% (n=150, run 0%) |
| live_parallel | 75.0% (n=16, run 0%) | 68.8% (n=16, run 0%) | 68.8% (n=16, run 0%) |
| live_parallel_multiple | 62.5% (n=24, run 0%) | 79.2% (n=24, run 0%) | 75.0% (n=24, run 0%) |
| live_simple | 84.0% (n=100, run 0%) | 85.0% (n=100, run 0%) | 82.0% (n=100, run 0%) |
| multi_turn_base | 69.0% (n=100, run 0%) | 71.0% (n=100, run 0%) | 71.0% (n=100, run 0%) |
| multiple | 91.0% (n=100, run 0%) | 92.0% (n=100, run 0%) | 95.0% (n=100, run 0%) |
| parallel | 89.0% (n=100, run 0%) | 87.0% (n=100, run 0%) | 88.0% (n=100, run 0%) |
| parallel_multiple | 77.0% (n=100, run 0%) | 80.0% (n=100, run 0%) | 75.0% (n=100, run 0%) |
| simple_python | 89.0% (n=100, run 0%) | 94.0% (n=100, run 0%) | 90.0% (n=100, run 0%) |

## evalplus  (items run by every model: 542)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| stock-1205 | 75.1% (407/542) | 71.3-78.5 | 0.9% (5) | 1388 | 684 | 10.659 |
| unc | 79.9% (433/542) | 76.3-83.0 | 1.1% (6) | 1427 | 746 | 9.871 |
| stock-now | 76.2% (413/542) | 72.4-79.6 | 1.3% (7) | 1376 | 694 | 7.429 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| stock-1205 - unc | -4.8 pt | -8.1 .. -1.5 | 29 / 55 | 0.006 |
| stock-1205 - stock-now | -1.1 pt | -3.9 .. +1.7 | 26 / 32 | 0.5118 |
| unc - stock-now | +3.7 pt | +0.5 .. +6.8 | 46 / 26 | 0.0245 |

| subset | stock-1205 | unc | stock-now |
|---|---|---|---|
| humaneval+ | 89.0% (n=164, run 0%) | 87.8% (n=164, run 0%) | 89.6% (n=164, run 1%) |
| mbpp+ | 69.0% (n=378, run 1%) | 76.5% (n=378, run 2%) | 70.4% (n=378, run 1%) |

## Macro average over benchmarks (equal weight)

| pair | diff | approx 95% CI |
|---|---|---|
| stock-1205 - unc | -1.1 pt | -3.1 .. +0.8 |
| stock-1205 - stock-now | -1.8 pt | -3.5 .. -0.1 |
| unc - stock-now | -0.7 pt | -2.5 .. +1.2 |
