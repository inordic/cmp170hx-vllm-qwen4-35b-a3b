# Night 4, 2026-12-08: a new production config

All times are UTC. The scripts are in [`bench/runs/n4/`](../bench/runs/n4/), the raw results in [`results/r/n4/`](../results/r/n4/), and the timestamped lines in [`results/logs/SUMMARY.md`](../results/logs/SUMMARY.md) under "night 4".

## Result

Production changed at 22:28 and passed certification at 23:00. The old and the new config:

| | Production until 12-08 | **Production since 12-08** |
|---|---|---|
| Weights | Beling86 W8A8-INT8 + vision | **Qwen's official FP8 checkpoint**, with Qwen's MTP update of 12-07 and our encoder (patches 02 and 03) |
| sm80 patch | snailbrainx, 12-04 (patch 01) | **snailbrainx, 12-08 (patch 04)** |
| n-gram table | 38 GB BF16, read from disk | **20.5 GB FP8, held in host RAM** |
| Drafting | DFlash2, 3 tokens | **Qwen's MTP head, 3 tokens** |
| KV cache | FP8, 1,048,576 per request, pool 1,369,485 | **BF16, 524,288 per request, pool 764,198** |

Measured with the same script in the same night ([`results.jsonl`](../results/r/n4/results.jsonl)):

| | Before | **After** | Change |
|---|---:|---:|---:|
| Prefill 16K / 64K / 250K, tok/s | 9,476 / 8,968 / 8,820 | **12,490 / 12,389 / 11,810** | +32% / +38% / +34% |
| Time to first token, fresh 4K / 16K prompt | 0.90 / 2.27 s | **0.34 / 1.27 s** | −63% / −44% |
| Decode, code, one user | 201.7 | **236.5** | +17% |
| Decode, copy | 249.9 | **335.6** | +34% |
| Decode after a 1K–250K document (median) | 177.1 | **228.7** | +29% |
| 4 / 8 / 16 users, total tok/s | 354 / 489 / 636 | **444 / 660 / 875** | +25% / +35% / +38% |
| Speed score (geometric mean of code, copy, documents, 8 and 16 users) | 1.000 | **1.304** | |
| EvalPlus, 542 items | 76.2% | **76.2%** | p = 1.0 |
| BFCL v4, 1,040 items | 82.2% | **82.4%** | p = 0.92 |
| Agent check ×10 | 199/200, 0 protocol faults | **197/200, 0 protocol faults** | |
| Needles at 250K and 500K | 5/5, 5/5 | **5/5, 5/5** | TTFT 22.1 s and 46.6 s |

The cost is the context window: 512K tokens per request instead of 1M. The best 1M profile of the night (`n4-fp8-ram`, the same without BF16 KV and MTP) scored 1.201 and is kept in [`config/variants/`](../config/variants/).

## The plan

Four stages, each measured with [`n4_measure.sh`](../bench/runs/n4/n4_measure.sh):
- **our test** ([`np_measure.py`](../bench/np_measure.py), temperature 0.6, thinking on): prefill 1K–250K, fresh time to first token, code and copy decode, decode after documents of 1K–250K, 4 / 8 / 16 users, function and tool checks;
- **the patch author's test** ([`snail_bench.py`](../bench/snail_bench.py), temperature 0, thinking off, 400 tokens): lists, code and prose at 1 / 8 / 16 users;
- **KL against production** on the 30,384-token probe.

The rules were written into the scripts before any run:
- a variant has to beat the stage's base by 2% on the speed score with all checks passing;
- BF16 KV at 512K is taken only if the score gains 3%, or prefill gains 8% at no score loss;
- MTP has to beat the DFlash2 profile by 2%;
- the winner goes to production only through [`n4_cert.sh`](../bench/runs/n4/n4_cert.sh). It goes back to the previous config if a basic check fails, if the agent check misses its bar (180 or more rows, 95% solved, 4 or fewer step caps, no malformed call), or if EvalPlus or BFCL is significantly worse than production's run of 12-07 (paired, p < 0.05).

The sm80 patch is now a switchable patch set. [`config/patchset.sh`](../config/patchset.sh) unpacks the files of patch set `v1` (patch 01) or `v4` (patch 04) into the vLLM install, and [`config/start.sh`](../config/start.sh) calls it when the profile sets `PATCHSET`. A profile therefore always starts on the files it was measured with, also at boot. The manifests are [`patchset-v1.sha256`](../patches/manifest/patchset-v1.sha256) and [`patchset-v4.sha256`](../patches/manifest/patchset-v4.sha256).

## Stage 1: snailbrainx's patch of 12-08 on the production weights

Patch 04 is snailbrainx's `patches/sm80.diff` at commit `fe4228b`. It applies to our build with offsets and one hunk at fuzz 3 ([`patch-v4.txt`](../results/r/n4/patch-v4.txt)). We ran it in its lossless mode: the drafter's lm_head in INT8 and its MLPs as W8A16 Marlin, with the target model untouched. The start log confirms both. DFlash2 drafted 3, 5 or 7 tokens.

| Variant | KV pool | Prefill, geometric mean | Code | Copy | After documents | 8 / 16 users | Score | Author's test, 1 user lists / code / prose |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| production (patch 01, k=3) | 1,369,485 | 8,057 | 201.7 | 249.9 | 177.1 | 489 / 636 | 1.000 | 328 / 270 / 221 |
| patch 04, k=3 | 1,306,120 | 7,346 | 204.6 | 256.7 | 182.6 | 472 / 608 | 0.998 | 337 / 258 / 235 |
| patch 04, k=5 | 1,263,926 | 7,695 | 207.4 | 268.8 | 170.3 | 478 / 591 | 0.993 | 448 / 304 / 254 |
| patch 04, k=7 | 1,221,306 | 8,024 | 210.7 | 253.2 | 156.1 | 429 / 531 | 0.927 | 522 / 276 / 236 |

- **On the INT8 weights the new patch is a tie.** k=3 scored 0.998. Its MoE tuning is for FP8 weights, and humming runs our INT8 experts on another path.
- **The two tests disagree on draft length.** The author's test is greedy, without thinking, and 400 tokens long. Lists there accept all drafts (4.0 of 4 at k=3), so longer drafts win: 522 tok/s for lists at k=7 against 328. Our test samples at 0.6 with thinking on, and adds documents and concurrency. There k=7 costs 12% after documents and 16% at 16 users, because the drafter only sees the last 2,048 tokens and every extra drafted token is verified through its own experts.
- **The output did not move:** KL against production 0.0096–0.0100, at the noise floor.

Stage 2 took k=3.

## Stage 2: the weights and where the n-gram table lives

| Variant | KV pool | Prefill 16K / 64K / 250K | TTFT 16K | Code | Copy | After documents | 4 / 8 / 16 users | Score | KL vs production |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| Qwen FP8, table on disk | 1,592,282 | 9,834 / 10,405 / 9,501 | 1.94 s | 224.9 | 264.4 | 193.4 | 381 / 511 / 671 | 1.073 | 0.0141 |
| **Qwen FP8, table in RAM** | 1,586,150 | **13,651 / 13,824 / 12,868** | **1.24 s** | **246.3** | **283.4** | 191.4 | **424 / 639 / 813** | **1.201** | 0.0142 |
| W8A8 + Qwen's FP8 table, in RAM | 1,308,164 | 12,847 / 13,063 / 12,200 | 1.25 s | 237.4 | 275.4 | 194.9 | 430 / 593 / 806 | 1.170 | 0.0121 |

- **The table now fits in RAM.** Night 3's BF16 table (38 GB) never got through model loading in the 48 GB container. The FP8 table is 20.5 GB. It loaded in 6 minutes, and the container kept 13 GB available. A fresh 16K prompt read 0.01 GB from disk instead of 3.7 GB.
- **The table in RAM is the biggest single gain of the night.** With the same FP8 weights, it added 32–39% prefill, 25% at 8 users and 21% at 16 users, and took 16K time to first token from 1.94 s to 1.24 s.
- **On FP8 weights the new patch pays.** Patch 04 tunes humming's MoE kernels for FP8 (`float8e4m3`) weights on the CMP's 74 SMs. With the table on disk, FP8 already scored 7% above production, and it decodes code 10% faster than W8A8 on the same patch (224.9 against 204.6). Night 1, without any sm80 patch, had found the two equal in decode. FP8 was not run on patch 01, so the share of this gain that comes from the tuning is not measured.
- **Why the FP8 weights rather than W8A8 with the FP8 table.** The 3% gap in score is within restart noise. FP8 has 21% more KV pool, a table quantized by Qwen rather than by us, and Qwen's MTP update without a graft. The quality question was answered in night 1: on EvalPlus, Qwen's FP8 and Beling86's W8A8 scored the same 75.1% (407/542). Beling86's card measures its W8A8 slightly closer to BF16 than the official FP8 on SM80 (mean KL 0.0345 against 0.0414). The paired benchmarks of the certification were the gate.

## Stage 3: BF16 KV at 512K

| Variant | KV pool | Prefill 16K / 64K / 250K | Code | Copy | After documents | 4 / 8 / 16 users | Score vs stage 2 |
|---|---:|---|---:|---:|---:|---|---:|
| FP8 KV, 1M | 1,586,150 | 13,651 / 13,824 / 12,868 | 246.3 | 283.4 | 191.4 | 424 / 639 / 813 | 1.000 |
| **BF16 KV, 512K** | 815,897 | 12,772 / 12,838 / 12,366 | 245.1 | 286.3 | **212.4** | **470 / 654 / 883** | **1.044** |

BF16 KV passed the 3% rule. It decodes 11% faster after documents and 9% faster at 16 users. Prefill gives back 4–7%. It also drops the FP8 rounding of the KV cache. The pool holds 815,897 tokens: one full 512K request and room beside it.

## Stage 4: Qwen's MTP update against DFlash2

Qwen replaced the MTP head of both checkpoints on 12-07 (FP8 repo commit `aeea6b3`, shards 31–33). Unsloth measured the new head at 0.85 / 0.68 / 0.54 acceptance per draft position, against 0.87 / 0.49 / 0.16 before. [`prep_n4.sh`](../bench/runs/n4/prep_n4.sh) downloads the three shards and checks their sha256. On the BF16 KV profile:

| Drafting | KV pool | Code | Copy | After documents | 4 / 8 / 16 users | Score vs DFlash2 | Author's test, 1 user lists / code / prose |
|---|---:|---:|---:|---:|---|---:|---|
| DFlash2, 3 tokens | 815,897 | **245.1** | 286.3 | 212.4 | **470** / 654 / **883** | 1.000 | 393 / 295 / 254 |
| MTP, 2 tokens | 776,529 | 239.9 | 299.9 | **239.4** | 436 / 656 / 821 | 1.016 | 306 / 277 / 247 |
| **MTP, 3 tokens** | 764,198 | 236.5 | 335.6 | 228.7 | 444 / **660** / 875 | **1.040** | 348 / 271 / 249 |
| MTP, 4 tokens | 752,060 | 223.9 | **371.1** | 216.3 | 438 / 595 / 780 | 0.994 | 391 / 279 / 232 |

MTP-3 cleared the 2% rule, but its win is uneven:
- **Copy (edits, rewrites) is 17% faster.**
- **Decode after documents is 8% faster, and it holds with length.** It reaches 244 tok/s after 128K and 258 after 250K, where DFlash2 gave 190 and 210. The MTP head reads the whole context, while DFlash2's drafter sees only the last 2,048 tokens.
- **Code for one user is 3.5% slower, and 4 users 6% slower.** The author's greedy test prefers DFlash2 too (code 295 against 271).

Both are lossless: the target verifies every drafted token.

## Certification

[`n4_cert.sh`](../bench/runs/n4/n4_cert.sh) made the winner `prod.env` at 22:22 and restarted. Health came at 22:28 (357 s, of which loading the table into RAM takes about 3 minutes).

| Test | Result |
|---|---|
| Function, multi-turn, tool stream (48 at 4 concurrent), effort (8 settings), vision | all pass |
| Needles at 250K and 500K | 5/5 and 5/5; TTFT 22.1 s and 46.6 s (11,356 and 10,756 tok/s) |
| Agent check ×10 | **197/200, 651 tool calls, 0 protocol faults, 0 step caps** ([`n4-final-agent.txt`](../results/r/n4/n4-final-agent.txt)). The 3 misses were at effort `off`: two `fs_edit`, one `retry_error` |
| Refusals, thinking off / high | 96 / 95 of 100 (stock W8A8: 93 / 95) |
| EvalPlus, 542 items, paired with production's run of 12-07 | 76.2% against 76.2%, 32 / 32 items won by each, p = 1.0 |
| BFCL v4, 1,040 items, paired | 82.4% against 82.2%, p = 0.92 |

Per-item scores are in [`qwen4-n4/`](../results/quality/qwen4-n4/high/), and the comparison is in [`compare_qwen4_n4.txt`](../results/quality/compare_qwen4_n4.txt).

**One BFCL subset leaned lower:** multi-turn base, 63/100 against 71/100. The pair is 15 items won by production against 7, p = 0.13, so it is not significant. Earlier runs of this subset scored 71% (uncensored, 12-05) and 62.6% (stock W8A8, 119/190, 12-05). A second run of the subset on the new production, at 23:03 ([`qwen4-n4-mt2/`](../results/quality/qwen4-n4-mt2/high/)), scored 66/100. Against production's run that is 15 items to 10, p = 0.42. **The two runs of the same config disagree on 27 items (12 and 15).** That is more than production disagrees with either of them (22 and 25), so one run of 100 items cannot separate the configs. Across all runs, the W8A8 weights scored 69%, 71% and 71% (12-05 stock, 12-05 uncensored, 12-07 stock), and the FP8 config 63% and 66%. That is a lean of about 6 points (p ≈ 0.1, rough pooled estimate), and it is followed up under [Still open](#still-open).

## 2026-12-09: FP16 instead of BF16

Users of other engines report faster and better results with an unquantized KV cache. Production's BF16 cache is already unquantized: it holds exactly what the model computes. llama.cpp's unquantized default is `f16`; vLLM's is the model's own format, BF16 for Qwen4. The open question was whether FP16, the other 16-bit format, does better than BF16 here ([`n5_kv16.sh`](../bench/runs/n4/n5_kv16.sh), [`n5b_fp16.sh`](../bench/runs/n4/n5b_fp16.sh)).
- **An FP16 cache with the BF16 model:** vLLM refuses to start, with `kv_cache_dtype="float16" is incompatible with dtype="bfloat16"`.
- **The whole model in FP16** (`--dtype float16`, which makes the cache FP16 too): Qwen4's attention code stops at start, with `Qwen4Exp QSA currently requires BF16`. The check is in vLLM's own model code (`models/qwen4_exp/nvidia/qsa.py` and `qsa_indexer.py`), not in the sm80 patch.

So FP16 is not an option for this model in vLLM. It could not have done better in any case: converting BF16 to FP16 is exact for ordinary values, and values above 65,504 become infinite.

**Production measured twice.** The same run re-measured production at 07:26 UTC, 9.5 hours after night 4:

| Run | Prefill geo | TTFT 16K | Code | Copy | After docs | 8 users | 16 users | Speed score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Night 4, 21:44 | 9,918 | 1.27 s | 236.5 | 335.6 | 228.7 | 659.5 | 875.0 | 1.026 |
| 12-09, 07:26 | 10,662 | 1.31 s | 227.1 | 328.8 | 234.4 | 625.8 | 840.8 | 1.000 |

The two runs agree on 96.27% of top-1 tokens, with an approximate KL of 0.0091. That is the restart noise for the same config: about 3% on speed and 0.009 on the KL probe.

## Still open

- **Divergence from BF16.** Prompt log-probabilities of the quality corpus were fetched for the FP8 weights on disk, for W8A8 with the FP8 table, and for the BF16 KV profile. They are to be scored against the BF16 reference on a second machine, which was not reachable tonight. Until then, the quality evidence is the paired EvalPlus and BFCL runs above, and night 1's EvalPlus tie.
- **The 1M profile.** `n4-fp8-ram` (FP8 KV, 1M, DFlash2 k=3) is the profile to switch to when a request needs more than 512K tokens. It scored 1.201 against the old production, against 1.304 for the new one.
- **Multi-turn tool use on the FP8 weights.** The lean above is the one quality signal of the night that points against FP8. The follow-up is the W8A8 weights on the same stack (FP8 table in RAM, patch 04, BF16 KV, the MTP update grafted in), measured for speed and for several runs of BFCL multi-turn against the FP8 config.
  - **First try, 23:11 UTC: interrupted.** The graft fetched all 31 MTP tensors of the update (1.72 GB, every one differs from the old head). The profile started in 833 s with 41.3 GiB of weights and a KV pool of 602,879 tokens, against 764,198 for the FP8 weights. The server then restarted from outside during the speed test, at 23:31. The container's journal shows no out-of-memory event, and 15 GB of RAM was free at 23:30. At boot, production came back on the certified FP8 profile by itself, as designed. The test is to be rerun.
- **DFlash2 on the FP8 weights with BF16 KV** is 3.5% faster on code for one user. A drafter that sees more than 2,048 tokens, or a mixed setup, could take both wins.
