## bfcl  (items run by every model: 1130)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-w8a8 | 77.8% (879/1130) | 75.3-80.1 | 0.0% (0) | 464 | 211 | 3.808 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|

| subset | qwen4-w8a8 |
|---|---|
| irrelevance | 74.0% (n=100, run 0%) |
| live_irrelevance | 77.3% (n=150, run 0%) |
| live_multiple | 75.3% (n=150, run 0%) |
| live_parallel | 75.0% (n=16, run 0%) |
| live_parallel_multiple | 62.5% (n=24, run 0%) |
| live_simple | 84.0% (n=100, run 0%) |
| multi_turn_base | 69.0% (n=100, run 0%) |
| multi_turn_long_context | 60.0% (n=30, run 0%) |
| multi_turn_miss_func | 53.3% (n=30, run 0%) |
| multi_turn_miss_param | 53.3% (n=30, run 0%) |
| multiple | 91.0% (n=100, run 0%) |
| parallel | 89.0% (n=100, run 0%) |
| parallel_multiple | 77.0% (n=100, run 0%) |
| simple_python | 89.0% (n=100, run 0%) |

## evalplus  (items run by every model: 542)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-w8a8 | 75.1% (407/542) | 71.3-78.5 | 0.9% (5) | 1388 | 684 | 10.659 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|

| subset | qwen4-w8a8 |
|---|---|
| humaneval+ | 89.0% (n=164, run 0%) |
| mbpp+ | 69.0% (n=378, run 1%) |

## lcb  (items run by every model: 175)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-w8a8 | 56.0% (98/175) | 48.6-63.1 | 30.3% (53) | 10812 | 10456 | 74.608 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|

| subset | qwen4-w8a8 |
|---|---|
| lcb_v6_easy | 100.0% (n=43, run 0%) |
| lcb_v6_hard | 26.2% (n=80, run 54%) |
| lcb_v6_medium | 65.4% (n=52, run 19%) |

## longctx  (items run by every model: 180)

| model | acc | 95% CI | runaway | tokens/item | reasoning tok | median latency s |
|---|---|---|---|---|---|---|
| qwen4-w8a8 | 99.4% (179/180) | 96.9-99.9 | 0.0% (0) | 348 | 217 | 4.178 |

| pair (A - B) | diff | 95% CI | A-only / B-only | p |
|---|---|---|---|---|

| subset | qwen4-w8a8 |
|---|---|
| longctx_110k | 100.0% (n=60, run 0%) |
| longctx_32k | 98.3% (n=60, run 0%) |
| longctx_64k | 100.0% (n=60, run 0%) |

