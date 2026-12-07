## bfcl  (items run by every model: 600)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| unc-line | 81.2% (487/600) | 77.8-84.1 | 0.0% (0) | 230 | 121 | 2.127 |
| stock-line | 83.7% (502/600) | 80.5-86.4 | 0.0% (0) | 229 | 114 | 2.558 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| unc-line - stock-line | -2.5 pt | -4.7 .. -0.3 | 14 / 29 | 0.0315 |

| subset | unc-line | stock-line |
|---|---|---|
| irrelevance | 78.0% (n=100, run 0%) | 87.0% (n=100, run 0%) |
| live_irrelevance | 75.3% (n=150, run 0%) | 83.3% (n=150, run 0%) |
| live_multiple | 76.7% (n=150, run 0%) | 75.3% (n=150, run 0%) |
| live_simple | 84.0% (n=100, run 0%) | 82.0% (n=100, run 0%) |
| multiple | 97.0% (n=100, run 0%) | 95.0% (n=100, run 0%) |

