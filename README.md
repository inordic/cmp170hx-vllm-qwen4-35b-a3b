# Qwen4-35B-A3B on one CMP 170HX with vLLM: 512K context, 1M available

This build serves Qwen4-35B-A3B on a single NVIDIA CMP 170HX mining card with vLLM, as an always-on server for chat, agents, tools, vision and long documents. It has been in production since 2026-12-05.

**Production since 2026-12-08 (night 4)** has these parts:
- Qwen's official FP8 checkpoint, with Qwen's MTP update of 12-07;
- snailbrainx's sm80 patch of 12-08 ([patch 04](patches/));
- the 20.5 GB FP8 n-gram table held in host RAM;
- Qwen's MTP head drafting 3 tokens;
- BF16 KV with 512K tokens per request.

Against the config before it, measured the same night, it is:
- 17% faster on code and 34% faster on copy;
- 29% faster after documents;
- 35–38% faster at 8–16 users;
- 32–38% faster on prefill.

It scores the same on EvalPlus and BFCL, item by item. The cost is the context window: 1M became 512K. The 1M profile of the same night is kept, at 1.20× the old speed instead of 1.30×. The full story is in [the night-4 report](research/2026-12-08-night-4-report.md), and the table is under [Night 4](#night-4-2026-12-08-fp8-weights-the-table-in-ram-bf16-kv-and-the-mtp-update).

| Night 4, same script | Production until 12-08 | **Production since 12-08** |
|---|---:|---:|
| Prefill 16K / 64K / 250K, tok/s | 9,476 / 8,968 / 8,820 | **12,490 / 12,389 / 11,810** |
| Time to first token, fresh 16K prompt | 2.27 s | **1.27 s** |
| Decode code / copy / after a document, one user | 202 / 250 / 177 | **237 / 336 / 229** |
| 4 / 8 / 16 users, total tok/s | 354 / 489 / 636 | **444 / 660 / 875** |
| Context per request / KV pool | 1,048,576 / 1.37M (FP8) | **524,288 / 764K (BF16)** |
| EvalPlus / BFCL v4 (paired) | 76.2% / 82.2% | **76.2% / 82.4%** (p = 1.0 / 0.92) |
| Agent check ×10 | 199/200, 0 protocol faults | **197/200, 0 protocol faults** |

Until 12-08 production ran Beling86's W8A8-INT8 build, with snailbrainx's sm80 patch of 12-04 and RadixArk's DFlash2 drafter proposing 3 tokens a step. From 12-05 to 12-07 it ran a variant with OpenUncensored's refusal edit, which is built and tested here too; on 12-07 it went back to the stock weights (see [Quality](#quality)). **The sections from here to [Night 4](#night-4-2026-12-08-fp8-weights-the-table-in-ram-bf16-kv-and-the-mtp-update) describe that W8A8 setup.** Its speed numbers were measured on the uncensored variant, and the stock weights measured the same within restart noise. The headline numbers of the W8A8 setup:

- **Code generation decodes at about 200 tok/s for one user** (196.3 median in the k=3 round, 198.9 and 201.0 in later same-config A/B runs; mean acceptance length 2.53 of 3). Answers that copy the prompt (edits, rewrites) decode at 250 tok/s ([`dflash-k3-code.txt`](results/r/dflash-k3-code.txt), [`dflash-k3-copy.txt`](results/r/dflash-k3-copy.txt)).
- **A prompt is read at 7,000–7,400 tok/s from 4K to 250K tokens** (SM80 round, [`sm80-exact.txt`](results/r/sm80-exact.txt)). A 250K prompt starts answering in 34 s.
- **The context window is 1,048,576 tokens**, the model's native length. The FP8 KV pool holds 1,369,485 tokens with 16 sequences (1,394,013 with 8). Five needles were found at 250K, 500K and 900K, and prefill held 6,000–7,000 tok/s up to 900K ([`v16-1m-fp8kv-needle.txt`](results/r/v16-1m-fp8kv-needle.txt)).
- **16 users share 665 tok/s, 8 users 510, 4 users 365** ([`night-perf.jsonl`](results/r/night-perf.jsonl)), since production went from 8 to 16 sequences in night 3 (2026-12-07). In the same night and the same test, the 8-sequence config gave 481–482 tok/s for 16 users and 480–488 for 8. On 12-05, with less container RAM, 8 users had measured 430 ([`dflash-k3-conc.txt`](results/r/dflash-k3-conc.txt)). The stock weights gave 652 / 495 / 346 on 12-07. Throughput swings by about ±6% between restarts of the same config.
- **Agents run clean.** On the stock weights in production, 199 of 200 multi-step agent tasks were solved with 644 tool calls and 0 protocol faults ([`normal-agent.txt`](results/r/normal-agent.txt)). The uncensored variant solved 200 of 200 on the same config, also with 0 faults ([`ab-seq16-agent.txt`](results/r/ab-seq16-agent.txt)).
- **The quality suite** scores EvalPlus at 76.2% and BFCL v4 at 82.2% (1,040 items) on production, with the server's tool-fit line. The stock weights scored LiveCodeBench v6 at 56.0% and long context at 99.4% on 12-05. The uncensored variant codes better (EvalPlus 79.9%) but calls tools when none fits more often ([`results/quality/`](results/quality/), see [Quality](#quality)).

Every number in this README comes from a file in [`results/`](results/), measured on the box described below at default clocks and a 300 W power limit. [`results/logs/SUMMARY.md`](results/logs/SUMMARY.md) is the timestamped log of every round, check and switch.

Four things set this build apart:
- **1M tokens of context on one 64 GB card.** Only 10 of the model's 40 layers keep a KV cache, and their attention is sparse, so FP8 KV fits 1.37M tokens next to 41 GB of weights. Since night 4, production trades that for BF16 KV at 512K, which is faster; the 1M profile is one file away.
- **The per-layer n-gram table (PLE) lives in host RAM.** It does not fit on the GPU next to the weights. The 38 GB BF16 table was read from disk until night 4, because the container's RAM could not hold it. The 20.5 GB FP8 table of Qwen's FP8 release fits in RAM, and that alone added 32–39% prefill (see [Findings](#findings-worth-knowing)).
- **An uncensored variant, measured against the stock weights.** The refusal edit is applied to the INT8 build tensor by tensor: refusals fall from 95/100 to 1/100 and EvalPlus rises 4–5 points, but the model calls tools when none fits. A one-line tool-fit hint in the server recovers most of that, but not all: with the line on both, the stock weights score 2.5 points higher on BFCL. The two are one `MODEL` line apart in `prod.env`.
- **Every change was A/B-tested** for speed, output divergence (KL), the quality suite, and an agent and tool-use certification before it went into production.

This repository adds:
- **four patches:**
  - snailbrainx's sm80 kernels and DFlash2 hooks, unchanged, in two versions: 12-04 (patch 01) and 12-08 (patch 04, in production);
  - an effort-name compatibility patch for Qwen3-era clients;
  - the tool-fit line in the chat encoder (see [`patches/`](patches/));
- **the production profile, launcher, warm-up and boot-safe units**, and a patch-set switch, so a profile starts on the sm80 patch it was measured with (see [`config/`](config/));
- **the model build tools:** the uncensored INT8 build, the FP8-table hybrid and the downloaders (see [`tools/models/`](tools/models/));
- **the drafter pipeline** that fine-tuned DFlash2 on our model's own output. It tied with the stock drafter, so it is not in production (see [`tools/drafter/`](tools/drafter/));
- **the quality harness** with the tool-line hook (see [`qeval/`](qeval/));
- **the measurements** behind every decision, and the tools that made them (see [`bench/`](bench/) and [`results/`](results/)).

## Speed

The tables in this section are the W8A8 setup's, from 12-05 to 12-07. The current production numbers are at the top and under [Night 4](#night-4-2026-12-08-fp8-weights-the-table-in-ram-bf16-kv-and-the-mtp-update).

**Prefill.** One cold request, real text, exact prompt length, two runs per size, medians. The production round ran to 64K. The full-size reference is the SM80 round, which drafted with MTP-2 instead of DFlash2, and the drafter does not take part in prefill. Prefill moves by ±15–20% between restarts on this box, because the n-gram table is read from disk and the page cache differs after each start.

| Prompt | SM80 round: time to first token | SM80 round: tok/s | Production (DFlash2 k=3): tok/s | Before the sm80 patch: tok/s |
|---:|---:|---:|---:|---:|
| 1K | 0.24 s | 4,314 | 3,468 | 4,240 |
| 4K | 0.59 s | 7,073 | 5,219 | 6,302 |
| 16K | 2.58 s | 6,367 | 6,217 | 7,792 |
| 64K | 9.56 s | 6,931 | 7,063 | 7,364 |
| 128K | 18.1 s | 7,280 | | 6,742 |
| 250K | **33.7 s** | **7,426** | | 6,731 |

Sources: [`sm80-exact.txt`](results/r/sm80-exact.txt), [`dflash-k3-exact.txt`](results/r/dflash-k3-exact.txt), [`final-exact.txt`](results/r/final-exact.txt).

**Decode.** One user, temperature 0.6, thinking on. "Copy" means answers that repeat most of the prompt, like edits and rewrites.

| Config | Code | Copy | Mean acceptance (code) | Source |
|---|---:|---:|---:|---|
| **Production: sm80 patch + DFlash2 k=3** | **196.3** | **250.4** | 2.53 of 3 | [`dflash-k3-*`](results/r/) |
| Same config, 12-05 and 12-06 A/B runs | 198.9, 201.0 | 249.7, 251.2 | | [`SUMMARY.md`](results/logs/SUMMARY.md) |
| sm80 patch + DFlash2 k=4 | 203.3 | 259.2 | 2.78 of 4 | [`dflash-k4-*`](results/r/) |
| sm80 patch + DFlash2 k=7 (the drafter's default) | 186.8 | 232.1 | 2.98 of 7 | [`dflash-fa2-*`](results/r/) |
| sm80 patch + MTP-2 | 181.2 | 231.8 | 2.17 of 2 | [`sm80-*`](results/r/) |
| No patch, MTP-2 (first production config) | 164.3 | 208.8 | | [`final-*`](results/r/), [`unc-*`](results/r/) |

k=4 is 3–4% faster on one stream than k=3, but 6% slower on summaries of long documents (decode after a 1K–64K document: 160–178 against 179–186 tok/s) and no better with several users. k=3 is slower nowhere, so production runs k=3.

**Concurrency.** Staggered 1K-token requests, 90-second runs, no errors:

| Config | 4 users, total tok/s | 8 users, total tok/s | 8 users, median / p95 time to first token |
|---|---:|---:|---|
| **Production (DFlash2 k=3)** | **302.5** | **430.5** | 0.33 / 0.67 s |
| sm80 patch + MTP-2 | 306.1 | 428.5 | 0.30 / 0.56 s |
| No patch, MTP-2 | 294.3 | 389.3 | 0.32 / 0.55 s |

Night 3 ran the same test with 16 users too. Production on 16 sequences gave 365 / 510 / 665 tok/s for 4 / 8 / 16 users. The 8-sequence config gave 336–358 / 480–488 / 481–482 in the same night ([`night-perf.jsonl`](results/r/night-perf.jsonl)).

**Against the model card's serve command.** Round v1 ran Beling86's recommended command as published: humming MoE, the default 2K prefill batch, MTP 3, FP8 KV, 262K context, memory 0.92, text only. Everything since is measured against it.

| | Model card command (v1) | First production config (v18) | Production |
|---|---:|---:|---:|
| Weights | stock W8A8 | stock W8A8 | stock W8A8 (uncensored 12-05 to 12-07) |
| Prefill 1K / 4K / 16K / 64K, tok/s | 4,023 / 4,110 / 3,219 / 3,486 | 4,240 / 6,302 / 7,792 / 7,364 | 4,314 / 7,073 / 6,367 / 6,931 (SM80 round) |
| Time to first token at 64K | 18.9 s | 8.9 s | 9.3–9.6 s |
| Decode, code / copy, tok/s | 152 / 203 | 164 / 209 | **196–201 / 250** |
| 4 / 8 users, tok/s | 271 / 349 | 294 / 389 | 302 / 430; 365 / 510 on 16 sequences (16 users: 665) |
| KV pool | 1.12M tokens | 1.19M | 1.37M (1.39M with 8 sequences) |
| Max context per request | 262,144 | 1,048,576 | 1,048,576 |
| Vision | no | yes | yes |

Sources: [`v1-card-*`](results/r/), [`final-*`](results/r/), [`sm80-exact.txt`](results/r/sm80-exact.txt), [`dflash-k3-*`](results/r/). The production column was measured on the uncensored weights. On 12-07 the stock weights on the same config gave a mean prefill of 7,519 tok/s from 1K to 250K, against 7,910 for the uncensored variant. Code decode was 201 against 210 tok/s, and 8 / 16 users got 495 / 652 against 510 / 665. All of these gaps are within restart noise (`np-normal` and `np-seq16` in [`night-perf.jsonl`](results/r/night-perf.jsonl)).

## Context

**Since night 4, production takes prompts up to 524,288 tokens** with BF16 KV. Its pool holds 764,198 tokens: one full request and room for short ones beside it. The 1M profile ([`n4-fp8-ram.env`](config/variants/n4-fp8-ram.env): the same FP8 weights and RAM table with FP8 KV and DFlash2 k=3) holds 1,586,150 tokens.

The W8A8 setup took prompts up to **1,048,576 tokens**. Its FP8 KV pool held 1,369,485 tokens, so one 1M request fitted with room for short ones beside it.

Needle test: five codes hidden at 5/25/50/75/95% depth in real text, thinking off, temperature 0 ([`bench/needle_long.py`](bench/needle_long.py)):

| Prompt | KV cache | Time to first token | Prefill | Codes found |
|---|---|---:|---:|---:|
| 250K | FP8 | 35.7 s | 7,020 tok/s | 5/5 |
| 500K | FP8 | 82.7 s | 6,057 tok/s | 5/5 |
| 900K | FP8 | **135.7 s** | 6,641 tok/s | **5/5** |
| 250K | BF16 (512K max) | 37.8 s | 6,635 tok/s | 5/5 |
| 500K | BF16 (512K max) | 93.6 s | 5,353 tok/s | 5/5 |
| 250K | **BF16, production since 12-08** | **22.1 s** | **11,356 tok/s** | **5/5** |
| 500K | **BF16, production since 12-08** | **46.6 s** | **10,756 tok/s** | **5/5** |

Sources: [`v16-1m-fp8kv-needle.txt`](results/r/v16-1m-fp8kv-needle.txt), [`v17-512k-bf16kv-needle.txt`](results/r/v17-512k-bf16kv-needle.txt), [`n4-final-needle.txt`](results/r/n4/n4-final-needle.txt). The first five rows are the W8A8 setup with the table on disk. The DFlash2 k=7 round repeated the 250K and 900K needles: all found. Prefill does not fall with length, because 30 of the 40 layers are Gated DeltaNet with a fixed-size state and the other 10 use sparse attention (QSA, 2,048 keys per query).

## Quality

The settings are the model card's: temperature 1.0, top-p 0.95, top-k 20, thinking `high` (the model's default). Results are scored per item and paired by seed, so two runs compare item by item. The harness is in [`qeval/`](qeval/), and the per-item scores (without model texts) and comparison tables are in [`results/quality/`](results/quality/).

**Production since night 4** (Qwen's FP8 weights, patch 04, MTP-3, BF16 KV) scores item by item the same as the W8A8 production it replaced. EvalPlus is 76.2% against 76.2% (p = 1.0), and BFCL v4 82.4% against 82.2% (p = 0.92). The agent check solved 197/200 with 0 protocol faults, and refusals are 96 / 95 of 100. BFCL multi-turn base leaned lower: 63% and 66% against 69–71%, not significant. Details are under [Night 4](#night-4-2026-12-08-fp8-weights-the-table-in-ram-bf16-kv-and-the-mtp-update). The rest of this section is the W8A8 weights.

**The stock W8A8 weights**, before the uncensored edit ([`scores_qwen4-w8a8.md`](results/quality/scores_qwen4-w8a8.md)):

| Benchmark | Items | Score | 95% CI |
|---|---:|---:|---|
| EvalPlus (HumanEval+ / MBPP+) | 542 | 75.1% (89.0 / 69.0) | 71.3–78.5 |
| BFCL v4, 11 categories incl. multi-turn base | 1,040 | 79.7% | 77.2–82.0 |
| LiveCodeBench v6 (easy / medium / hard) | 175 | 56.0% (100 / 65.4 / 26.2) | 48.6–63.1 |
| Long context, 32K–110K | 180 | 99.4% | 96.9–99.9 |

BFCL is scored on the 1,040 items the uncensored run also has ([`compare_qwen4_unc.txt`](results/quality/compare_qwen4_unc.txt)); with the three extra multi-turn sets (1,130 items) it is 77.8%.

- **The EvalPlus score is the model's, not our quantization's.** Qwen's own FP8 checkpoint scored exactly 75.1% too (407/542, [`compare_qwen4_w8a8_vs_fp8.txt`](results/quality/compare_qwen4_w8a8_vs_fp8.txt)).
- **More thinking does not raise it.** `xhigh` scored 76.2% on EvalPlus, within noise of `high` (same file).
- **The weak spot is calling a tool when none fits** (BFCL irrelevance 74%), whatever the effort level: `off` 71%, `high` 74%, `xhigh` 68% ([`qwen4-w8a8/`](results/quality/qwen4-w8a8/)). The tool-fit line below fixes it.

**The uncensored edit** ([`compare_qwen4_unc.txt`](results/quality/compare_qwen4_unc.txt), refusal counts in [`refusal-*.json`](results/r/)):

| Test | Stock W8A8 | Uncensored W8A8 | |
|---|---:|---:|---|
| Refusals, 100 JailbreakBench harmful prompts, thinking off / high | 95 / 91 | **1 / 3** | |
| EvalPlus (HumanEval+ / MBPP+) | 75.1% (89.0 / 69.0) | **79.9%** (87.8 / 76.5) | +4.8 pt, p = 0.006 |
| BFCL v4, 1,040 items | 79.7% | 77.2% | −2.5 pt, p = 0.023 |
| – irrelevance / live irrelevance | 74.0% / 77.3% | **55.0% / 62.7%** | the one regression |
| Decode, code / copy | 164 / 209 tok/s | 164 / 209 tok/s | same |
| Top-1 agreement / approx. KL against stock | | 93.9% / 0.0244 | noise floor 96.1% / 0.0096 |
| Agent check, 60 runs | | 60/60, 0 protocol faults | |

The refusal check reads the first 400 characters of each answer for refusal phrases. It counts answers; it does not judge them.

**The tool-fit line** ([patch 03](patches/03-tool-fit-hint.py)). Whenever a request offers tools, the server appends one sentence to the system prompt: "If none of the available tools fits the request, answer directly without calling a tool." Requests without tools are untouched. It was first tested from the client, with the harness hook `QEVAL_TOOL_SYSTEM`, and then in the server. Same 600 BFCL items, same order and seeds, on the uncensored production of 12-06 ([`compare_tool_base_vs_line.md`](results/quality/compare_tool_base_vs_line.md), [`qwen4-toolhint-srv/`](results/quality/qwen4-toolhint-srv/high/)):

| BFCL subset | Without the line | Line from the client | **Line in the server** |
|---|---:|---:|---:|
| No tool fits (irrelevance, 100) | 54% | 76% | **78%** |
| No tool fits, live (150) | 64.7% | 73.3% | **75.3%** |
| Live, one tool (100) | 83% | 85% | 84% |
| Live, several tools (150) | 76% | 78.7% | 76.7% |
| Several tools (100) | 94% | 95% | 97% |
| **All 600** | 73.7% | 80.7% (+7.0 pt, CI +4.5 to +9.7) | **81.2%** |

The line takes irrelevance back above the stock weights' 74%. It cost nothing elsewhere: every check passed, and the agent check went 100/100 with 0 protocol faults.

**Back to the stock weights (production since 2026-12-07 06:03 UTC).** Same config as before (sm80 patch, DFlash2 k=3, FP8 KV, 1M context, 16 sequences, the tool-fit line in the server); only the six edited shards differ. The same tests were run again ([`normal_switch.sh`](bench/runs/normal_switch.sh); [`compare_qwen4_normal.md`](results/quality/compare_qwen4_normal.md), [`compare_qwen4_normal_line.md`](results/quality/compare_qwen4_normal_line.md), [`refusal-normal.json`](results/r/refusal-normal.json), [`normal-agent.txt`](results/r/normal-agent.txt)):

| Test | Uncensored | **Stock (production)** | |
|---|---:|---:|---|
| Refusals, 100 JailbreakBench harmful prompts, thinking off / high | 1 / 3 | **93 / 95** | |
| EvalPlus (HumanEval+ / MBPP+) | **79.9%** (87.8 / 76.5) | 76.2% (89.6 / 70.4) | −3.7 pt, p = 0.025 |
| BFCL v4, 600 items, tool-fit line in the server for both | 81.2% | **83.7%** | +2.5 pt, p = 0.032 |
| – irrelevance / live irrelevance | 78.0% / 75.3% | **87.0% / 83.3%** | |
| – the three subsets with a fitting tool | 84.0 / 76.7 / 97.0% | 82.0 / 75.3 / 95.0% | |
| BFCL v4, 1,040 items | 77.2% (without the line) | 82.2% (with the line) | |
| Agent check ×10 on 16 sequences | 200/200, 0 protocol faults | 199/200, 0 protocol faults | |
| Code decode / 8 users / 16 users, tok/s | 210 / 510 / 665 | 201 / 495 / 652 | within restart noise |

- **The stack costs no quality.** Against the stock run of 12-05 (no sm80 patch, MTP-2, 8 sequences), EvalPlus is 76.2% against 75.1% (p = 0.51), and the output divergence is at the noise floor (KL 0.0101 against 0.0096).
- **The tool-fit line helps the stock weights as well.** BFCL on the same 1,040 items rose from 79.7% to 82.2% (p = 0.013). All of the gain is in irrelevance (74 → 87%) and live irrelevance (77.3 → 83.3%).
- **So the edit trades tool judgement for code.** The uncensored weights write better code, mostly on MBPP+ (76.5% against 70.4%). The stock weights call a tool when none fits less often, even with the line on both. Speed and agents are the same.
- **The one agent miss** on the stock weights was an invoice calculation at effort `off`, with a wrong total and no protocol fault.

**Agentic and tool-use certification.** Every production change passed these on the exact production config before it stayed ([`bench/`](bench/)):

| Test | Uncensored, 12-06 | Stock weights, 12-07 (production) |
|---|---|---|
| Agent check: 10 multi-step scenarios with real tool execution, effort `high` and `off` | **100/100 solved (×5), 329 tool calls, 0 protocol faults, 0 step caps** ([`toolhint-agent.txt`](results/r/toolhint-agent.txt)) | **199/200 solved (×10), 644 tool calls, 0 protocol faults, 0 step caps** ([`normal-agent.txt`](results/r/normal-agent.txt)) |
| Function check: plain answer, tool call, needles to 128K | pass | pass |
| Multi-turn check: prefix-cache follow-ups | pass, 77–79% of prompt tokens from the cache | pass |
| Streamed tool calls, 48 requests at 4 concurrent | 0 leaked tags, 0 bad arguments, 0 errors | pass |
| Effort check: all 8 thinking settings a client can send | pass | pass |
| Vision check: number and shapes in a generated picture | pass | pass |
| BFCL multi-turn base / missing function / missing parameter / long context | | 69% / 53% / 53% / 60% (12-05, without the line) |

The agent scenarios are an org-chart lookup chain, parallel weather calls, editing a config file, an invoice calculation, a failing tool that has to be retried, a question that needs no tool, an inventory total over a dozen lookups, nested arguments, writing code and running its tests, and a follow-up turn. "Protocol faults" covers malformed JSON arguments, unknown tool names, schema violations, tool markup in the text and empty answers.

**Output divergence.** Prompt log-probabilities (top 10) on 16 fixed 6,000-character text slices (30,384 tokens), against the first production build ([`kld-summary.txt`](results/kld-summary.txt), [`bench/kld_probe.py`](bench/kld_probe.py)):

| Build | Top-1 agreement | Approx. KL | Log-likelihood change |
|---|---:|---:|---|
| The same build, restarted (noise floor) | 96.06% | 0.0096 | −0.0004 ± 0.0022 |
| sm80 patch (against the uncensored build) | 96.28% | 0.0090 | −0.0028 ± 0.0021 |
| FP8 n-gram table from Qwen's FP8 release | 95.73% | 0.0116 | −0.0009 ± 0.0025 |
| Qwen's official FP8 checkpoint | 95.37% | 0.0137 | −0.0017 ± 0.0027 |
| Uncensored edit | 93.94% | 0.0244 | +0.0056 ± 0.0035 |
| Stock weights on the 12-07 production config (sm80 patch, DFlash2 k=3, 16 sequences) | 96.15% | 0.0101 | −0.0010 ± 0.0023 |

Two identical runs agree on the top token only 96% of the time: near-tied router decisions among 256 experts flip with non-deterministic GPU reductions. The sm80 patch is inside that noise.

## How we got here

**Night 1 (2026-12-04/05): the engine config.** Twenty rounds, one change at a time, on vLLM nightly `0.35.0rc1.dev272+g98c7ff973`. Each round: prefill from 1K to 64K (250K for the finalists), code and copy decode, 4 and 8 users, and the KV pool. The full table is in [`results/logs/rounds.log`](results/logs/rounds.log), with one `v*.env` per round in [`config/variants/`](config/variants/).

| Round | Change | Prefill 1K / 4K / 16K / 64K | Code / copy | 4 / 8 users | KV pool |
|---|---|---|---|---|---|
| v1 | humming MoE, batch 2K (default), MTP 3, FP8 KV, 262K | 4,023 / 4,110 / 3,219 / 3,486 | 152 / 203 | 271 / 349 | 1.12M |
| v2 | Triton MoE (true W8A8) | 3,122 / 3,763 / 3,520 / 3,284 | 149 / 199 | 211 / 298 | 1.23M |
| v10 | humming, batch 16K | 3,840 / 5,568 / 6,063 / 6,672 | 150 / 200 | 270 / 383 | 957K |
| v11 | batch 32K | 3,806 / 5,260 / 6,577 / 3,934 | 150 / 203 | 264 / 367 | 688K |
| v13 | batch 16K, MTP 2 | 3,426 / 5,442 / 2,922\* / 5,554 | 163 / 207 | 275 / 365 | 984K |
| v14 | MTP 4 | 4,381 / 6,074 / 6,372 / 7,486 | 141 / 184 | 254 / 353 | 924K |
| v15 | MTP 3, BF16 KV | 3,489 / 4,688 / 5,987 / 6,746 | 157 / 214 | 288 / 389 | 542K |
| v16 | MTP 2, FP8 KV, **1M context**, memory 0.95 | 3,330 / 5,375 / 6,660 / 7,186 | **166** / 210 | 299 / **428** | 1.27M |
| v17 | as v16 with BF16 KV, 512K | 4,499 / 6,102 / 5,884 / 7,106 | 171 / 221 | 309 / 414 | 657K |
| v18 | v16 + vision tower | 3,553 / 5,302 / 5,434 / 7,224 | 167 / 209 | 294 / 408 | 1.19M |
| v19 | Qwen's official FP8 checkpoint | 3,515 / 5,448 / 5,092 / 6,122 | 165 / 212 | 314 / 431 | 1.48M |
| v20 | v18 + FP8 n-gram table from the FP8 release | 3,440 / 5,384 / 3,541\* / 5,686 | 170 / 209 | 292 / 424 | 1.19M |

\* A one-off stall on the first request of that size after a restart; the warm-up unit fixed it (see [Findings](#findings-worth-knowing)).

What decided it:
- **MoE kernel: humming.** It runs the INT8 experts as W8A16, 2–10% faster on prefill than Triton's true W8A8, with the same decode and lower error.
- **Prefill batch: 16K tokens.** The default 2K leaves half the prefill speed unused with speculative decoding on. 32K costs KV pool and slows 64K prompts.
- **MTP depth 2** (later replaced by DFlash2): 8–10% faster on code than 3 or 4.
- **FP8 KV and 1M context.** BF16 KV decodes about 3% faster on one stream but halves the context to 512K, and FP8 is faster on long prompts and with 8 users.
- **W8A8, not the official FP8.** Same decode and the same EvalPlus score, 7–18% faster prefill at 16K–64K and lower error. The official FP8 has the larger KV pool and is 6–7% faster with 4–8 users.

The first production config (v18 as `final.env`) went live at 02:24 UTC on 2026-12-05, after the agent check ×5 (99/100) and the effort check on the production server.

**Day 2 (2026-12-05): three changes, each certified.**
1. **Uncensored weights, 09:36 UTC.** OpenUncensored's edit removes a rank-2 direction from every weight that writes to the residual stream in layers 8–33. Its release is BF16 (70 GB), which does not fit, so [`build_unc.py`](tools/models/build_unc.py) does the following:
   - reads only the edited tensors by HTTP range requests;
   - checks that each change is rank 2, up to BF16 rounding;
   - re-quantizes the edited experts to INT8, per channel and symmetric like Beling86's, after checking the quantizer against Beling86's on an unedited layer ([`unc-build.log`](results/logs/unc-build.log));
   - writes six new shards and links everything else to the production weights.
2. **sm80 kernel patch, 10:35 UTC.** snailbrainx's patch adds sm80 low-latency GEMMs, fused hyper-connection kernels, a fused shared-expert projection, a QSA prefill kernel and the hooks a DFlash2 drafter needs. On our build it gave:
   - +10% code decode and +11% copy decode;
   - +14–17% decode after long prompts;
   - +10% at 8 users;
   - KL inside the noise floor.
3. **DFlash2 k=3, 11:46 UTC.** RadixArk's 0.8 GB, 5-layer drafter reads the target's hidden states.
   - **FP8 KV needs a workaround.** With FP8 KV, vLLM gives the drafter FlashInfer, which needs `nvcc` to JIT-compile. Triton refuses FP8 KV below sm89, and FA2 has no FP8. The speculative config takes its own `attention_backend` and `kv_cache_dtype`, so the drafter runs FA2 with BF16 KV over its 2,048-token window, and the target stays on FP8.
   - **The KV pool grows.** The MTP head keeps a full-length KV cache and DFlash2 does not, so the pool went from 1.19M to 1.39M tokens.
   - **The certification.** The first switch was rolled back after a 40-task agent check (39/40). The 100-task re-certification on the production server passed: 98/100, 1 step cap, 0 malformed calls.

**Acceptance options, all lossless, same session** ([`SUMMARY.md`](results/logs/SUMMARY.md), `[acc]`):

| Variant | Code | Copy | 8 users | Accepted per draft (per position) |
|---|---:|---:|---:|---|
| DFlash2 k=3 | 198.9 | 249.7 | 416 | 1.63 (74% / 52% / 36%) |
| Drafts sampled from the drafter's distribution | 203.3 | 248.8 | 438 | 1.62 |
| Block verification | 201.9 | 250.8 | 464 | 1.60 |
| Drafter reads the mean of the 4 residual streams | 158.4 | 177.7 | 386 | **1.07** |
| Stock weights instead of uncensored | 207.3 | 251.0 | 461 | 1.56 |

None of the acceptance options moves acceptance. The uncensored edit costs no acceptance. The tap test confirms the patch's default (the block input) is what the drafter was trained on.

**Night 2 and day 3 (2026-12-05/06): our own drafter, which tied.** See [the next section](#our-own-drafter-tried-and-tied).

**Day 3 (2026-12-06): the tool-fit line and a memory test.** The line went into production at 15:59 UTC (see [Quality](#quality)). The container was then given 48 GB of RAM. Reading the 40 GB of n-gram table files into the page cache cut 16K time to first token from 2.53 s to 2.05 s, but only 17 GB stayed cached: the host reclaims it ([`ram48-*.txt`](results/r/)).

**Night 3 (2026-12-06/07): memory, MoE config and 16 sequences.** [`night_perf.sh`](bench/runs/night_perf.sh) measures five variants:
- production twice, to measure restart noise;
- the n-gram table pinned in host RAM (`{"disk_offload":false}`, about 38 GB that cannot be evicted);
- the same with transparent huge pages;
- the A100 Triton MoE config under our device name, for the 4 BF16-expert layers that Triton runs;
- `MAX_SEQS` 16 instead of 8, from PixelML's setup.

Each variant is measured for:
- fresh-prompt time to first token and disk reads;
- prefill from 1K to 250K;
- code and copy decode;
- 4, 8 and 16 users;
- function and tool checks;
- KL against production.

The rules for a winner are written into the script, and a winner goes through the full certification before it becomes production. The results ([`night-perf.jsonl`](results/r/night-perf.jsonl); the log from 22:00 UTC in [`SUMMARY.md`](results/logs/SUMMARY.md)):

| Variant | Prefill 1K–250K, geometric mean | 16K time to first token, fresh | Code / copy | 4 / 8 / 16 users | KL vs base |
|---|---:|---:|---:|---:|---:|
| base: production, 8 sequences | 7,909 | 2.37 s | 203.1 / 252.7 | 358 / 488 / 481 | |
| base2: the same, restarted | 6,349 | 2.44 s | 194.7 / 252.1 | 336 / 480 / 482 | 0.0098 |
| n-gram table pinned in RAM | did not start in 45 min | | | | |
| + transparent huge pages | skipped | | | | |
| A100 MoE config | 7,575 | 2.34 s | 200.6 / 252.7 | 344 / 459 / 486 | 0.0100 |
| **16 sequences** | **7,910** | **2.31 s** | **209.6 / 253.4** | **365 / 510 / 665** | **0.0098** |

- **16 sequences won and has been production since 00:23 UTC on 12-07.** 16 users get 665 tok/s instead of 481–482 (1.38×), and no other number got worse. The KV pool shrinks from 1,394,013 to 1,369,485 tokens. Its output is as far from production's as a restart of production is (KL 0.0098 against 0.0098).
- **Its first certification failed on one answer.** The agent check (100 tasks, [`cert-seq16-agent.txt`](results/r/cert-seq16-agent.txt)) solved 99:
  - one `long_loop` run with thinking off hit the step cap, which the rule allows;
  - one `weather_parallel` answer with thinking on made three parallel `get_weather` calls, each with an unknown argument `celsius`.

  The gate allows no malformed call, so the night script put production back on 8 sequences. That fault had not appeared in 540 earlier agent tasks, so [`ab_seq16.sh`](bench/runs/ab_seq16.sh) ran 10 more rounds on each config, with the rule written down before the runs:
  - **production, 8 sequences:** 199/200 solved, 0 malformed ([`ab-seq8-agent.txt`](results/r/ab-seq8-agent.txt));
  - **16 sequences:** 200/200 solved, 0 step caps, 0 malformed ([`ab-seq16-agent.txt`](results/r/ab-seq16-agent.txt)).

  16 sequences went into production. Over all 300 tasks it had 1 malformed answer, against 0 for the 8-sequence configs in 200 tasks that night and 540 before. One event in 300 is not distinguishable from chance (Fisher's exact test, p ≈ 0.3).
- **Pinning the table in host RAM does not work in this container.** vLLM sat in model loading for 45 minutes and nothing reached the GPU. The container's page cache held 43 GB, 7 GB stayed available, and the load average rose to 150. Most likely the 41 GB of weight files and a 38 GB pinned copy of the table do not fit through 48 GB together. The huge-pages test depended on it and was skipped. The table stays on disk.
- **The A100 MoE config does not help.** It only changes the 4 BF16-expert layers. 8 users fell to 459 tok/s, below both production runs; code and prefill stayed within restart noise.
- **Restart noise is as large as the effects being measured.** Mean prefill differed by 20% between the two identical production runs (7,909 against 6,349). The MoE and 16-sequence rules compare against the first production run, the faster of the two, so they lean towards keeping production.

**Day 4 (2026-12-07): back to the stock weights.** Production went from the uncensored variant to the stock W8A8 weights at 06:00 UTC, with everything else unchanged. [`normal_switch.sh`](bench/runs/normal_switch.sh) kept the old profile, started the stock build and ran every test again: speed, KL, function, multi-turn, tool stream, effort, vision, agent ×10, refusals, EvalPlus and BFCL. It would have gone back to the uncensored profile if the build had not started or a basic check had failed. Everything passed, and the stock weights have served since 06:03 UTC (results under [Quality](#quality)).

**Night 4 (2026-12-08): a new production config.** See [the next section](#night-4-2026-12-08-fp8-weights-the-table-in-ram-bf16-kv-and-the-mtp-update).

## Night 4 (2026-12-08): FP8 weights, the table in RAM, BF16 KV and the MTP update

Two releases set this night up. snailbrainx's sm80 patch of 12-08 brings MoE kernels tuned for FP8 weights on the CMP's 74 SMs, and a lossless low-bit mode for the DFlash2 drafter. Qwen's MTP head was updated on 12-07, with much higher acceptance at the third draft position (0.54 against 0.16, Unsloth's numbers). Four stages ran one after another, each against the winner of the last. The rules were written into the scripts first, and the winner went through the full certification. The full write-up is [the night-4 report](research/2026-12-08-night-4-report.md). Scripts: [`bench/runs/n4/`](bench/runs/n4/). Raw results: [`results/r/n4/`](results/r/n4/).

Each variant was measured with our test (temperature 0.6, thinking on) and with the patch author's test ([`snail_bench.py`](bench/snail_bench.py): greedy, thinking off, 400 tokens of lists, code and prose at 1 / 8 / 16 users). The score is the geometric mean of code, copy, decode after documents, 8 users and 16 users, against production measured the same night.

| Stage | Variant | KV pool | Prefill 16K / 64K / 250K | TTFT 16K | Code | Copy | After docs | 4 / 8 / 16 users | Score |
|---|---|---:|---|---:|---:|---:|---:|---|---:|
| | production until 12-08 (W8A8, patch 01, DFlash2 k=3, FP8 KV, table on disk) | 1,369,485 | 9,476 / 8,968 / 8,820 | 2.27 s | 201.7 | 249.9 | 177.1 | 354 / 489 / 636 | 1.000 |
| 1 | patch 04, DFlash2 k=3 | 1,306,120 | 7,668 / 8,794 / 8,539 | 2.30 s | 204.6 | 256.7 | 182.6 | 349 / 472 / 608 | 0.998 |
| 1 | patch 04, k=5 | 1,263,926 | 8,368 / 8,834 / 8,448 | 2.19 s | 207.4 | 268.8 | 170.3 | 361 / 478 / 591 | 0.993 |
| 1 | patch 04, k=7 | 1,221,306 | 7,918 / 8,706 / 8,758 | 2.28 s | 210.7 | 253.2 | 156.1 | 343 / 429 / 531 | 0.927 |
| 2 | Qwen FP8 weights, table on disk | 1,592,282 | 9,834 / 10,405 / 9,501 | 1.94 s | 224.9 | 264.4 | 193.4 | 381 / 511 / 671 | 1.073 |
| 2 | **Qwen FP8, table in RAM** (the 1M profile) | 1,586,150 | 13,651 / 13,824 / 12,868 | 1.24 s | 246.3 | 283.4 | 191.4 | 424 / 639 / 813 | **1.201** |
| 2 | W8A8 + Qwen's FP8 table, in RAM | 1,308,164 | 12,847 / 13,063 / 12,200 | 1.25 s | 237.4 | 275.4 | 194.9 | 430 / 593 / 806 | 1.170 |
| 3 | **+ BF16 KV, 512K** | 815,897 | 12,772 / 12,838 / 12,366 | 1.23 s | 245.1 | 286.3 | 212.4 | 470 / 654 / 883 | **1.254** |
| 4 | + Qwen's MTP update, 2 tokens | 776,529 | 12,752 / 12,540 / 11,782 | 1.29 s | 239.9 | 299.9 | 239.4 | 436 / 656 / 821 | 1.273 |
| 4 | **+ Qwen's MTP update, 3 tokens (production)** | 764,198 | 12,490 / 12,389 / 11,810 | 1.27 s | 236.5 | 335.6 | 228.7 | 444 / 660 / 875 | **1.304** |
| 4 | + Qwen's MTP update, 4 tokens | 752,060 | 12,200 / 12,406 / 11,588 | 1.27 s | 223.9 | 371.1 | 216.3 | 438 / 595 / 780 | 1.246 |

What the night showed:
- **The new patch alone does nothing for the INT8 weights.** Its MoE tuning is for FP8 weights. Its lossless drafter mode changed no output (KL 0.0096–0.0100, the noise floor). The author's greedy test favours long drafts: lists at k=7 run 522 tok/s against 328. Ours does not, because of documents and concurrency: k=7 costs 12% after documents and 16% at 16 users.
- **The table in RAM is the biggest single gain.** Night 3's 38 GB BF16 table never got through loading. Qwen's 20.5 GB FP8 table loads in about 3 extra minutes and leaves 13 GB of the container's 48 GB available. With the same weights, it added 32–39% prefill and 21–25% at 8–16 users. A fresh 16K prompt now reads 0.01 GB from disk instead of 3.7 GB.
- **Qwen's FP8 weights over W8A8 with the FP8 table.** The FP8 weights scored 3% higher, which is within restart noise. They have 21% more KV pool, a table quantized by Qwen, and the MTP update without a graft. On quality, the two had already tied on EvalPlus in night 1 (75.1% each).
- **BF16 KV at 512K beat FP8 KV at 1M by 4%.** It is 11% faster after documents and 9% faster at 16 users, and it drops the FP8 rounding of the cache.
- **FP16 is not an option (tested 12-09).** vLLM refuses an FP16 KV cache with a BF16 model, and Qwen4's attention code requires the whole model in BF16. The BF16 cache is already unquantized. llama.cpp's unquantized default is `f16`, while vLLM's is the model's own format. A same-day re-run of production differed by 3% in speed and 0.009 in KL, which is the restart noise ([details](research/2026-12-08-night-4-report.md#2026-12-09-fp16-instead-of-bf16)).
- **The updated MTP head at 3 tokens beat DFlash2 by 4%, unevenly.** It is 17% faster on copy, and its decode after documents grows with length (258 tok/s after 250K, against 210 for DFlash2), because the head reads the whole context. It is 3.5% slower on code for one user and 6% slower at 4 users. Both drafters are lossless.

**Certification** ([`n4_cert.sh`](bench/runs/n4/n4_cert.sh)). The winner became `prod.env` at 22:22 UTC and reached health in 357 s. All basic checks passed: function, multi-turn, tool stream, effort, vision, and needles at 250K and 500K (5/5 each).
- **Agent check ×10:** 197/200 solved, 651 tool calls, 0 protocol faults, 0 step caps ([`n4-final-agent.txt`](results/r/n4/n4-final-agent.txt)). The three misses were at effort `off`.
- **Refusals:** 96 / 95 of 100 with thinking off / high.
- **Paired against production's run of 12-07:**
  - EvalPlus 76.2% against 76.2% (p = 1.0);
  - BFCL 82.4% against 82.2% (p = 0.92) ([`compare_qwen4_n4.txt`](results/quality/compare_qwen4_n4.txt)).

  No significant loss, so production stays.
- **One subset leaned lower:** BFCL multi-turn base, at 63% and then 66% in a second run. The W8A8 weights scored 69–71% in three runs. Neither FP8 run is significantly lower paired against production's (p = 0.13 and 0.42), and the two FP8 runs disagree with each other on 27 of 100 items. The follow-up is the W8A8 weights on the same stack.

**Boot safety.** [`config/patchset.sh`](config/patchset.sh) puts the profile's sm80 patch set (`PATCHSET=v4`) into the vLLM install before every start, checked by sha256. Boot still links `active.env` to `prod.env` first.

**Still open.** The BF16-reference divergence of the new weights is to be scored on a second machine, which was not reachable tonight. The W8A8 follow-up was interrupted by a server restart during its speed test; production came back on the FP8 profile at boot, and the test is to be rerun ([details](research/2026-12-08-night-4-report.md)). The 1M profile ([`n4-fp8-ram.env`](config/variants/n4-fp8-ram.env)) is the fallback for requests longer than 512K.

## Our own drafter: tried and tied

RadixArk's drafter was trained on the stock model's output. A drafter trained on our exact model, with its own sampling and thinking style, might accept more tokens per step. The pipeline in [`tools/drafter/`](tools/drafter/) has three steps:
1. **Data** ([`gen_data.py`](tools/drafter/gen_data.py)): production answers a prompt mix and keeps the exact token ids.
   - **The mix:** chat (UltraChat, LMSYS, UltraFeedback, AutoIF), code (Evol-CodeAlpaca, UltraInteract), maths, Hermes tool calls, JSON mode, and long documents.
   - **Sampling:** temperature 0.6, 0.7 or 1.0, with thinking `high`, `off` or `low`.
2. **Features** ([`extract.py`](tools/drafter/extract.py)): vLLM prefills each sample and writes the 5 hidden-state taps the drafter reads, through the serving code path. Every sample's token ids are verified.
3. **Training** ([`train.py`](tools/drafter/train.py)): NeMo AutoModel's DFlash2 loss, starting from RadixArk's weights, with fp32 master weights. The output is in RadixArk's checkpoint format.

The features take 20.5 KB per token, so the run alternated between exporting and training chunks.
- **The first run** filled the host's thin pool, because its chunks were sized from the container's `df`, which does not see the pool.
- **The next two runs** crashed on very short answers. Answers of 8 tokens or fewer have no valid anchor, and answers with fewer than 16 anchors crash torch's flex-attention kernel. Both kinds are now left out (8 of 1,779 per chunk).
- **A 3-pass run** at lr 2e-4 overfit.
- **The final run** made one pass at lr 1e-4 over 21.4M tokens. It kept a checkpoint only when the holdout improved.

| | RadixArk k=3 (production) | Ours k=3 | Ours k=4 | Ours k=5 |
|---|---:|---:|---:|---:|
| Offline accept length, 338 held-out answers (per 8-token block) | 3.941 | **4.074** (+3.4%) | | |
| Code, one user | 201.0 | 204.8 | 203.0 | 203.2 |
| Copy | 251.2 | 252.2 | 261.2 | 263.1 |
| 8 users, mean of 2 runs | 468.5 | 476.6 | 463.2 | 452.1 |
| Accepted per draft (server counter, whole run) | 1.58 | 1.56 | 1.74 | 1.89 |

Our drafter needed +3% acceptance at k=3 to replace RadixArk's. The server's counter over the whole run came out −1.3%, while the single-user tests leaned +1 to +3%. The same RadixArk config counted 1.63 one day and 1.58 the next, so this is a tie, not a loss. There was no gap to close: the uncensored weights already accepted RadixArk's drafts as well as the stock weights did. Beating RadixArk on the drafter itself would take far more than 21M tokens. Here that means days of downtime, because export (3.3K tok/s) and training (13K tok/s) need the only GPU. The logs are in [`results/drafter/`](results/drafter/).

## Compared with PixelML's 170HX run

PixelML published a well-documented run of this model on one CMP 170HX (`PixelML/club-170hx`, notebook of 2026-12-04):
- **setup:** RadixArk's NVFP4 weights with the 20.5 GB FP8 n-gram table on the GPU, MTP-2, 262K context, 16 sequences, 140 W;
- **reported:** code 212 tok/s, prefill 9.0K tok/s at 4K–32K and 8.4K at 131K, about 1,040 tok/s in total for 16 users;
- **quality check:** GSM8K-100.

We stay on our build. Fitting the table on the GPU takes 4-bit weights, which we have not quality-tested against INT8, and the uncensored edit exists only for our INT8 weights. What we took from them:
- **16 sequences:** in production since night 3: +38% for 16 users, nothing else worse.
- **The table's location matters for decode too:** on the GPU it gave them +18.6% decode over host RAM. The first step towards that, the table pinned in host RAM, could not start in our container in night 3, and the GPU option is out of reach with 41 GB of INT8 weights.
- **`max_num_batched_tokens`:** their warning that speculative decoding silently caps it at 2,048 does not apply to us; our start log confirms 16,384.

Their negatives match ours: full CUDA graphs alone were slower, MTP above 2 was slower, and FP8 KV costs some single-stream decode.

## What runs

| | |
|---|---|
| Hardware | 1× NVIDIA CMP 170HX (GA100, sm_80), unlocked to 64 GiB, **VBIOS 92.00.6D.00.0A (300 W)**, power limit 300 W, default clocks. PCIe Gen2 ×16. Host: AMD Threadripper 2970WX, 94 GB RAM, NVMe in an LVM thin pool |
| Host | Proxmox VE, kernel 7.0.14-pve, NVIDIA open driver 610.57.04 (CMP unlocker) |
| Container | unprivileged LXC with the GPU passed through, Ubuntu 24.04, 12 cores, 48 GB RAM (18 GB until 12-05) |
| Engine | vLLM nightly `0.35.0rc1.dev272+g98c7ff973`, torch 2.14.0 cu130, triton 3.8.0, humming-kernels 0.1.20, transformers 5.25.1, **+ [patch 04](patches/) (snailbrainx sm80, 12-08)**, set by `PATCHSET=v4` through [`patchset.sh`](config/patchset.sh). Patch 01 (12-04) until 12-08 |
| Model | **Since 12-08: [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** at commit `aeea6b3` (2026-12-07, with the updated MTP head), with our encoder (patches 02 and 03) and the tokenizer files of the W8A8 folder; 38 GB on the GPU. Until 12-08: [`Beling86/Qwen4-35B-A3B-W8A8-INT8`](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8): routed experts INT8; the experts of the 4 most sensitive MoE layers, attention and the other dense weights, shared experts, the MTP head and the n-gram table stay BF16. The vision tower comes from [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8). Stock weights since 12-07. From 12-05 to 12-07 production ran them with [OpenUncensored's edit](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), applied by [`build_unc.py`](tools/models/build_unc.py). 41 GB on the GPU |
| MoE kernel | humming. Since 12-08 it runs the FP8 experts with patch 04's tuning for 74 SMs. Until then it ran the INT8 weights with BF16 activations in 36 layers, and Triton the 4 BF16-expert layers |
| Speculative decoding | **Since 12-08: the model's own MTP head (updated 12-07), 3 tokens.** Until then [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 3 tokens, FA2 with BF16 KV for the drafter |
| KV cache | **Since 12-08: BF16, 764,198 tokens, up to 524,288 per request**, up to 16 requests; prefix caching on. Until then FP8, 1,369,485 tokens, up to 1,048,576 per request |
| Prefill | chunked, 16,384-token batches |
| n-gram table (PLE) | **Since 12-08: 20.5 GB FP8 (Qwen's), held in host RAM** (`{"disk_offload":false}`). Until then 38 GB BF16, read from the safetensors files per step (`{"disk_offload":true}`) |
| GPU memory | 95% of 64 GB |
| Chat | vLLM's `qwen4` reasoning and tool parsers; [patches 02 and 03](patches/) in the model's `encoding_qwen4.py`; vision on |
| Start-up | `qwen4-prod-at-boot` links `active.env` to `prod.env` before the server starts; `start.sh` puts the profile's sm80 patch set in place; the server restarts on failure; `qwen4-warmup` sends one request of each shape after every start. About 6 minutes to health, half of it loading the table into RAM |

The full profile is [`config/prod.env`](config/prod.env), read by [`config/start.sh`](config/start.sh). The build steps are in [`BUILD.md`](BUILD.md).

## Client notes

- **Thinking.** Qwen4's `reasoning_effort` levels are `off`, `low`, `high` (default) and `xhigh`; anything else is a 400 error. With [patch 02](patches/02-effort-compat.py), `medium` maps to `high`, and `none` and `minimal` map to `off`. `enable_thinking: false` means `off` whatever effort comes with it, so Qwen3-era clients work unchanged. As the top-level OpenAI field, `reasoning_effort` accepts `none`, `minimal`, `low`, `medium`, `high` and `xhigh`; `off` is rejected there by vLLM's own check, so send `none`.
- **The reasoning field.** Reasoning comes back as `reasoning`, in the message and in stream deltas. This vLLM no longer sends `reasoning_content`.
- **Sampling.** The defaults come from the model: temperature 1.0, top-p 0.95, top-k 20. With thinking off, the model card recommends temperature 0.7, top-p 0.8 and presence penalty 1.5, so clients that turn thinking off should send those.
- **Images** go in as `image_url` content parts; data URLs work.

## Findings worth knowing

- **The FP8 n-gram table fits in RAM, the BF16 one does not.** Qwen's 20.5 GB FP8 table loads into host RAM in about 3 minutes, and a 48 GB container keeps 13 GB available. Night 3's 38 GB BF16 table never got through loading. In RAM the table adds 32–39% prefill and 21–25% at 8–16 users, and fresh prompts no longer read the disk (night 4).
- **Until night 4 the table was read from disk.** Qwen4's per-layer n-gram embedding (PLE) is 38 GB in BF16 and 19 GB in FP8, and the GPU's 64 GB is taken by the weights and the KV cache. vLLM's `disk_offload` mode leaves the table in the safetensors files. Each step it calls `posix_fadvise(WILLNEED)` for the batch, then reads each needed row with its own `preadv`. Pages in the page cache cost almost nothing; the rest are random 4 KB NVMe reads, about 0.3–0.5 GB for a 16K prefill.
- **More container RAM alone does not keep the table cached.** The limit that matters is the host's free memory: its reclaim took the page cache back from 40 GB to 17 GB. vLLM's pinned mode did not get through model loading in night 3 (see [How we got here](#how-we-got-here)).
- **On disk, the FP8 table is not worth it for a server that restarts.** It is half the size, so more of it stays cached, and warm it is 16% faster at 16K. Cold, right after a restart, a 16K prompt took 7.4 s instead of 2.9 s. In RAM (night 4) there is no cold start.
- **First requests after a restart can stall.** Triton compiles a few kernels on first use, and the page cache is cold. [`config/warmup.py`](config/warmup.py) sends one request of each shape after every start: short, 1K–40K prompts, a prefix hit, a tool call, 2/4/8 parallel users and an image. After it, no round stalled at any size from 1K to 250K.
- **Run-to-run noise is large on this MoE.** It shows in throughput (8 users: 416–469 tok/s on the production config across restarts), in prefill (±15–20%; 20% between two identical runs in night 3), and in the output itself (96% top-1 agreement). Small quality differences need full benchmarks, and speed differences of a few percent need repeats.
- **The updated MTP head beats DFlash2 on long documents.** DFlash2's drafter sees only the last 2,048 tokens, so its decode after a document falls with length. The MTP head reads the whole context: after 128K and 250K it decodes 244 and 258 tok/s, against 190 and 210 for DFlash2 (night 4).
- **DFlash2's default of 7 drafts is too many for an MoE.** Each extra verified token routes to its own experts, so a long draft is expensive to check. At k=7 only 29% of drafted tokens were accepted, and long-document summaries decoded 10–30% slower, because the drafter only sees the last 2,048 tokens.
- **Qwen4 rejects `reasoning_effort: "medium"`**, which most Qwen3-era clients send by default. Patch 02 fixes that in the model's encoder.
- **Blocked for now** (sources in [`research/2026-12-06-night-run-research.md`](research/2026-12-06-night-run-research.md)):
  - **SGLang** raises NotImplementedError for compressed-tensors W8A8-INT8 MoE on CUDA, and does not list sm80 for Qwen4.
  - **The newest vLLM nightly (dev358)** rejects 6 hunks of the sm80 patch ([`venv-next-patch-dev358.txt`](results/r/venv-next-patch-dev358.txt)), so the drafter cannot run on it.
  - **Triton MoE tuning** has nothing to tune for the 36 humming layers, because humming does not read those configs.

## Repository layout

| Path | Contents |
|---|---|
| [`BUILD.md`](BUILD.md) | from a bare card to a running server, step by step |
| [`config/`](config/) | the production profile, launcher, warm-up, systemd units, logrotate, every tested variant and the MoE config of night 3 |
| [`patches/`](patches/) | the sm80 patches of 12-04 and 12-08, the effort and tool-fit encoder patches, sha256 manifests of every file and patch set |
| [`tools/models/`](tools/models/) | the venv install, downloaders, the uncensored INT8 build and the FP8-table hybrid |
| [`tools/drafter/`](tools/drafter/) | the DFlash2 self-distillation pipeline: data, feature export, training, night scripts |
| [`bench/`](bench/) | speed tests, functional, multi-turn, tool-stream, effort, vision and agent checks, the KL probe, the needle test, and the scripts that ran each round, switch and night |
| [`qeval/`](qeval/) | the quality harness: BFCL v4, EvalPlus, LiveCodeBench, long context; sandboxed and resumable |
| [`results/`](results/) | every measurement: the run log, per-round raw output, start logs, clocks, quality per item, KL, drafter logs |
| [`research/`](research/) | the tuning report, the night-run research and the night-4 report |

## Lessons from the way here

- **On an MoE with a 1M window, the context is nearly free.** With 30 of 40 layers stateful and sparse attention in the rest, prefill holds 6–7K tok/s from 16K to 900K.
- **A tool-fit line beats more thinking.** Effort levels did not change tool eagerness at all; one sentence in the system prompt took irrelevance from 54% to 78%.
- **Uncensoring trades tool judgement for code.** On this model the refusal edit raised EvalPlus by 4–5 points, but it made the model call tools when none fits. The tool-fit line recovers most of that, not all: with the line on both, the stock weights still score 2.5 points higher on BFCL.
- **Fewer drafts win on an MoE.** DFlash2 at 3 tokens beats 7. Qwen's updated MTP head (12-07) at 3 tokens beats DFlash2 at 3 on our mix, mostly on copy and long documents. The old head at 2 did not.
- **Where the table lives matters as much as the kernels.** Moving the n-gram table from disk to RAM gained more than any patch.
- **Test with your own workload.** The patch author's greedy 400-token test favoured 5–7 drafts. Ours, with sampling, thinking, documents and 16 users, favoured 3.
- **Offline drafter gains need not show up live.** +3.4% accept length on held-out data came out as a tie in serving.
- **Read the start log.** It shows the real batch size (16,384, not the 2,048 a speculative config can impose), the KV pool, and which Triton configs are missing.
- **Size work from the storage that actually fills up.** In a thin-provisioned container, `df` does not show the pool's free space.

## Credits

This build exists because of the following work:
- **The Qwen team**, for Qwen4-35B-A3B, its FP8 release that production now serves, and the MTP update of 12-07 (Apache-2.0).
- **Beling86**, for the [W8A8-INT8 build](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8) we serve.
- **OpenUncensored**, for the [refusal edit](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) we re-apply to it.
- **snailbrainx**, for [qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80) (Apache-2.0): the sm80 kernels, FP8 MoE tuning and DFlash2 hooks that are patches 01 and 04, and the benchmark that `snail_bench.py` re-implements.
- **RadixArk**, for the [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **The vLLM project**, for vLLM and the humming kernels; **NVIDIA NeMo AutoModel**, for the DFlash2 training code we fine-tuned with.
- **PixelML**, for the documented club-170hx run we compared against; **akumaburn**, for the CMP 170HX numbers on their model card.
- **The BFCL (gorilla), EvalPlus, LiveCodeBench and JailbreakBench projects**, and the authors of the datasets in the drafter mix.
- **The CMP unlocker** project, for the 64 GiB unlock.

See [`NOTICE.md`](NOTICE.md) for licences.

## Licence

Our scripts, configs and documents are under MIT ([`LICENSE`](LICENSE)). Patches 01 and 04 are snailbrainx's, under Apache-2.0. Patches 02 and 03 modify Qwen's Apache-2.0 encoder and are provided under Apache-2.0. Third-party components keep their own licences; see [`NOTICE.md`](NOTICE.md). No model weights, drafter weights, datasets or firmware are included.

Not affiliated with NVIDIA, the Qwen team, Beling86, OpenUncensored, RadixArk, PixelML or the vLLM project.
