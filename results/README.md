# Results

Every number in the README comes from a file here. All runs used one CMP 170HX at default clocks and a 300 W power limit. Times are UTC.

| Path | Contents |
|---|---|
| [`logs/SUMMARY.md`](logs/SUMMARY.md) | the timestamped log of everything from 2026-12-04 to 12-08: every round, check, A/B, quality run, switch and incident, one line per result, tagged by run (`[v16-1m-fp8kv]`, `[unc]`, `[sm80]`, `[acc]`, `[drafter-run]`, `[toolhint]`, `[night-perf]`, `[normal]` …) |
| [`logs/rounds.log`](logs/rounds.log) | night 1's rounds v1–v20 in one table |
| [`logs/unc-build.log`](logs/unc-build.log) | the uncensored INT8 build: quantizer check, per-layer rank-2 check, shards written |
| [`logs/quality-*.log`](logs/) | the quality-suite runs' progress logs |
| [`r/`](r/) | raw output of every test, named `<run>-<test>` (below) |
| [`quality/`](quality/) | per-item quality scores and the comparison tables |
| [`r/n4/`](r/n4/) | night 4: `results.jsonl` (one line per variant: memory, prefill, time to first token, code, copy, decode after documents, 4/8/16 users, the patch author's test, KL, KV pool, env), the stage tables `stage1.md`, `stage2.md` and `stage34.md`, the author's test per variant (`*-snail.txt`), per-test JSON (`exact-`, `decode-`, `copy-`, `toolstream-`), start logs, the patch output, the MTP graft log, and the certification's agent, needle and refusal files |
| [`kld-summary.txt`](kld-summary.txt) | every output-divergence comparison (top-1 agreement, approx. KL, log-likelihood change) |
| [`drafter/`](drafter/) | the drafter nights: data run, LR pilots, the six training chunks, the holdout split, the best checkpoint's step |

## `r/`: one file per run and test

`<run>` is the profile name from [`config/variants/`](../config/variants/) (`v1-card` … `v20-fp8ple`, `final`, `unc`, `sm80`, `dflash-fa2` = DFlash2 k=7, `dflash-k4`, `dflash-k3`), night 3's variants (`np-base`, `np-base2`, `np-moe`, `np-seq16`) and the stock weights of 12-07 (`np-normal`), or the name of a check (`prod`, `prod-k3`, `cert-k3`, `cert-seq16`, `ab-seq8`, `ab-seq16`, `normal`, `toolhint`, `ram48`, `irr`, `tooltest`).

| Test | Script | Format |
|---|---|---|
| `-exact.txt` | [`perf_exact.py`](../bench/perf_exact.py) | one JSON line per run: `size`, `prompt` tokens, `ttft` s, `pp` prefill tok/s, `gen`, `tg` decode tok/s |
| `-code.txt`, `-copy.txt` | [`decode_code.py`](../bench/decode_code.py), [`copy_decode.py`](../bench/copy_decode.py) | one JSON line per request, then a summary line with the median tok/s and the mean acceptance length |
| `-conc.txt` | [`conc_stagger.py`](../bench/conc_stagger.py) | one line per load: users, total tok/s, requests, time to first token median and p95, tok/s per stream, errors |
| `-stall.txt`, `ram48-*.txt` | [`stall.sh`](../bench/stall.sh), [`ram48.sh`](../bench/ram48.sh) | ten fresh 4K and 16K prompts: time to first token and engine disk reads |
| `-needle.txt` | [`needle_long.py`](../bench/needle_long.py) | per size: time to first token, prefill, codes found |
| `-func.txt`, `-multi.txt`, `-tools.txt` | [`func_check.py`](../bench/func_check.py), [`multiturn_check.py`](../bench/multiturn_check.py), [`tool_stream_check.py`](../bench/tool_stream_check.py) | per case, then the pass line |
| `-agent.txt` | [`agent_check.py`](../bench/agent_check.py) | per scenario and effort: solved, tool calls, faults; JSON lines per run; `TOTAL` |
| `night-perf.jsonl` | [`np_measure.py`](../bench/np_measure.py) | one JSON line per night-3 and night-4 variant: memory, fresh-prompt time to first token and disk reads, prefill 1K–250K, code, copy, 4/8/16 users, checks |
| `-warmup1.txt`, `-warmup2.txt` | [`warmup.py`](../config/warmup.py) | the warm-up, run twice before each round: the second pass shows what the first one compiled |
| `-startlog.txt` | | the vLLM log from start to health: resolved config, KV pool size, MoE kernel and config warnings, CUDA-graph capture |
| `clocks-*.csv` | [`round.sh`](../bench/runs/round.sh) | SM and memory clock, power, temperatures, utilisation and throttle reasons, sampled during the round |
| `refusal-*.json` | [`refusal_check.py`](../bench/refusal_check.py) | per prompt: refusal yes/no, empty, answer length, finish reason. No texts |
| `sm80-patch.txt`, `venv-next-patch*.txt` | | `patch` output for patch 01 on our build and on nightly dev358 |
| `fp8q-evalplus.log`, `irr-*.log`, `tooltest-*.log`, `toolhint-bfcl.log` | qeval | progress of the FP8 EvalPlus run, the effort and irrelevance runs, and the tool-line BFCL runs |

The A/B rounds of the acceptance options (`acc-*`), the stock-weights control (`stock-k3`) and the drafter (`ab-*`) were measured on a running server. Their numbers are lines in [`logs/SUMMARY.md`](logs/SUMMARY.md); only their start logs are files. The same holds for night 3's variants (`np-*`), whose numbers are also in `night-perf.jsonl`. The pinned-RAM variant never reached health, so it has no start log.

## `quality/`

Per run: `<tag>/<effort>/<bench>.jsonl.gz` with one line per item, plus `<bench>.meta.json` (every setting and the command line) and `<bench>.summary.json` (scores by subset, tokens, latency).
- **Fields kept per item:** id, subset, repeat, seed, correct, score, status, prompt and completion tokens, estimated reasoning tokens, latency, time to first token, runaway, tool-call count, raw tool markup, API error, and the bench-specific bins (LiveCodeBench difficulty, long-context bin and depth).
- **Left out:** the model's texts and code.

| Tag | What | Benches |
|---|---|---|
| `qwen4-w8a8` | stock W8A8, the first production build (v18), effort `high`; plus `xhigh` EvalPlus and `off`/`xhigh` irrelevance | BFCL (1,130), EvalPlus, LiveCodeBench, long context |
| `qwen4-fp8` | Qwen's official FP8 checkpoint | EvalPlus |
| `qwen4-unc` | uncensored W8A8 | BFCL (1,040), EvalPlus |
| `qwen4-tool-base`, `qwen4-tool-line` | production on 12-06, without and with the tool-fit line from the client | BFCL 600 |
| `qwen4-toolhint-srv` | production with the line in the server (patch 03) | BFCL 600 |
| `qwen4-normal` | the stock weights on the 12-07 production config (sm80, DFlash2 k=3, 16 sequences, line in the server) | BFCL (1,040), EvalPlus |
| `qwen4-n4` | production since 12-08: Qwen's FP8 weights, patch 04, the table in RAM, BF16 KV, MTP-3 | BFCL (1,040), EvalPlus |
| `qwen4-n4-mt2` | the same config, a second run of BFCL multi-turn base | BFCL multi-turn base (100) |

| Comparison | |
|---|---|
| [`scores_qwen4-w8a8`](quality/scores_qwen4-w8a8.md) | the stock W8A8 build on all four benches, with CIs and subsets |
| [`compare_qwen4_w8a8_vs_fp8`](quality/compare_qwen4_w8a8_vs_fp8.md) | W8A8 at `high` and `xhigh` against the official FP8 on EvalPlus |
| [`compare_qwen4_unc`](quality/compare_qwen4_unc.md) | stock against uncensored, BFCL and EvalPlus |
| [`compare_tool_base_vs_line`](quality/compare_tool_base_vs_line.md) | the tool-fit line from the client |
| [`compare_qwen4_normal`](quality/compare_qwen4_normal.md) | the stock weights of 12-05 and 12-07 against the uncensored weights, BFCL and EvalPlus |
| [`compare_qwen4_normal_line`](quality/compare_qwen4_normal_line.md) | uncensored against stock, both with the line in the server, BFCL 600 |
| [`compare_qwen4_n4`](quality/compare_qwen4_n4.txt) | night 4's production against the 12-07 production, paired, BFCL and EvalPlus |

The irrelevance runs at effort `off` and `xhigh` have no paired table; their scores are in `qwen4-w8a8/{off,xhigh}/bfcl_irr.summary.json`.
