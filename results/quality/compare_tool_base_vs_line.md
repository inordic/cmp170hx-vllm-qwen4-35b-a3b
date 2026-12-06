## bfcl  (items run by every model: 600)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| base | 73.7% (442/600) | 70.0-77.0 | 0.2% (1) | 229 | 134 | 2.441 |
| line | 80.7% (484/600) | 77.3-83.6 | 0.0% (0) | 218 | 110 | 2.297 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|
| base - line | -7.0 pt | -9.7 .. -4.5 | 13 / 55 | 0.0 |

| subset | base | line |
|---|---|---|
| irrelevance | 54.0% (n=100, run 0%) | 76.0% (n=100, run 0%) |
| live_irrelevance | 64.7% (n=150, run 1%) | 73.3% (n=150, run 0%) |
| live_multiple | 76.0% (n=150, run 0%) | 78.7% (n=150, run 0%) |
| live_simple | 83.0% (n=100, run 0%) | 85.0% (n=100, run 0%) |
| multiple | 94.0% (n=100, run 0%) | 95.0% (n=100, run 0%) |

