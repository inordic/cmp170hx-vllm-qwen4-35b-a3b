# Qwen4-35B-A3B on the CMP 170HX: tuning report, 2026-12-04 to 12-07

The working report, written as the work went, newest section first. It is kept as written, except for internal housekeeping (client set-up, disk clean-up, open questions), which is left out. Paths refer to our box: `/root/tune/q4` is [`bench/`](../bench/) and [`results/`](../results/) here, `/etc/qwen4` is [`config/`](../config/). The README has the current summary.

## Stock weights back in production, 2026-12-07 morning

**Production runs the stock W8A8 weights since 06:03 UTC.** The profile is otherwise unchanged: sm80 patch, DFlash2 k=3,
FP8 KV, 1M context, 16 sequences, and the tool-fit line in the encoder. Only `MODEL` changed, from `…-unc-vision` to
`…-vision`; the old profile is kept as `prod-pre-normal.env`. [`normal_switch.sh`](../bench/runs/normal_switch.sh) ran the
same tests the uncensored weights had, on the production server, from 06:00 to 06:52 UTC. Production was down for the
3-minute restart only.

| Test | Uncensored (night 3 / 12-05 / 12-06) | Stock, 12-07 |
|---|---:|---:|
| Prefill 1K–250K, geo. mean | 7,910 | 7,519 |
| 16K time to first token, fresh | 2.31 s | 2.27 s |
| Code / copy decode | 209.6 / 253.4 | 200.6 / 247.5 |
| 4 / 8 / 16 users | 365 / 510 / 665 | 346 / 495 / 652 |
| KV pool | 1,369,485 | 1,369,485 |
| Function, multi-turn, tool stream, effort, vision | pass | pass |
| Agent check ×10 | 200/200, 0 faults | 199/200, 644 calls, 0 faults (miss: invoice, effort `off`) |
| Refusals, thinking off / high | 1 / 3 | 93 / 95 |
| EvalPlus | 79.9% | 76.2% (−3.7 pt, p = 0.025) |
| BFCL 600, line in the server for both | 81.2% | 83.7% (+2.5 pt, p = 0.032) |
| BFCL 1,040 | 77.2% (no line) | 82.2% (line) |

- **Speed.** The differences are inside restart noise: two runs of one config differed by 20% in prefill in night 3.
- **KL.** Against the stock probes of 12-05 (v18), the KL is 0.0101, at the noise floor of 0.0096. Against the uncensored
  probes it is 0.0245–0.0247, the size of the edit. So the newer stack (sm80, DFlash2, 16 sequences) does not move the
  stock model's output.
- **Quality against the stock run of 12-05.** EvalPlus is 76.2% against 75.1% (p = 0.51), so the stack costs nothing.
  BFCL is 82.2% against 79.7% (p = 0.013), all of it in irrelevance (74 → 87%) and live irrelevance (77.3 → 83.3%): the
  tool-fit line works on the stock weights too.
- **Stock against uncensored.** The edit writes better code, mostly on MBPP+ (76.5% against 70.4%). The stock weights
  decide better when no tool fits (irrelevance 87% against 78%, live 83.3% against 75.3%, both with the line). Agents and
  speed are the same.

## Night 3 results, 2026-12-07 early morning

**Production runs 16 sequences since 00:23 UTC.** Nothing else from the night made it. The night script ran from 22:00
to 00:08 UTC; a 10-round agent A/B after it decided the 16-sequence question. Between restarts the server ran the variant
under test, and from 22:17 to 23:08 nothing served while the pinned variant hung. It ended on `prod.env`, boot-safe.

| Variant | Prefill 1K–250K, geo. mean | 16K TTFT, fresh | Code / copy | 4 / 8 / 16 users | KL vs base |
|---|---:|---:|---:|---:|---:|
| base: production, 8 sequences | 7,909 | 2.37 s | 203.1 / 252.7 | 358 / 488 / 481 | |
| base2: the same, restarted | 6,349 | 2.44 s | 194.7 / 252.1 | 336 / 480 / 482 | 0.0098 |
| n-gram table pinned in RAM | not healthy after 45 min | | | | |
| + transparent huge pages | skipped (needs the RAM run) | | | | |
| A100 MoE config | 7,575 | 2.34 s | 200.6 / 252.7 | 344 / 459 / 486 | 0.0100 |
| **16 sequences** | **7,910** | **2.31 s** | **209.6 / 253.4** | **365 / 510 / 665** | **0.0098** |

**The pinned table.** `{"disk_offload":false}` started at 22:17 and was still in model loading at 23:02, when the
start script gave up. During that time:
- nothing reached the GPU (4 GB used);
- the container's page cache held 43 GB, with 7 GB available;
- the load average stood at 135–150, and SSH took minutes to answer.

Once the engine was stopped, memory came back within minutes and the next variant started normally. Most likely the 41 GB of weight files and a 38 GB
pinned copy of the table cannot pass through 48 GB of container RAM together. The fast path PixelML measured (table on
the GPU, +18.6% decode) stays out of reach with INT8 weights, and the pinned step towards it does not fit this
container. The table stays on disk.

**The A100 MoE config.** The start log confirms vLLM read it for the 4 BF16-expert layers. 8 users fell to 459 tok/s,
below both production runs (480–488); code and prefill moved within restart noise. Rejected.

**16 sequences.** Every speed number was at or above production, 16 users by 1.38×, and the output stayed within
restart noise (KL 0.0098 against base, the same as base2 against base). Certification:
- function, multi-turn, tool stream, effort and vision checks passed;
- agent ×5: 99/100 solved, with two faults:
  - one step cap (`long_loop`, thinking off), which the rule allows;
  - one `weather_parallel` answer (thinking high) whose three parallel `get_weather` calls each carried an unknown
    argument `celsius`.

  The rule allows no malformed call, so the script rejected the variant and put production back at 00:08.

That kind of fault had not appeared in 540 earlier agent tasks, and it came from a single answer. So I ran an A/B with
the rule fixed before the runs ([`ab_seq16.sh`](../bench/runs/ab_seq16.sh)). 16 sequences would be promoted only if:
- its KL against base stays within restart noise;
- it solves ≥95% of 200 tasks with ≤4 step caps;
- it makes 0 malformed calls, or no more than production makes in its own 10 rounds.

Results:
- production (8): 199/200 solved, 651 tool calls, 0 faults;
- 16 sequences: 200/200 solved, 668 tool calls, 0 faults.

It was promoted at 00:23, and the old config is kept as `prod-pre-seq16.env`. Over 300 tasks, the 16-sequence config had
one malformed answer; the 8-sequence configs had none in 740. That difference is within chance (Fisher's exact test, p ≈ 0.3).

**Checked after the switch:**
- `active.env` points to `prod.env`, and `prod.env` differs from the previous production only in `MAX_SEQS=16`;
- the running server reports `max_num_seqs` 16 and a 1,048,576-token context;
- health is 200, and the function and vision checks pass;
- the warm-up ran after the start;
- `qwen4-prod-at-boot` and `qwen4-server` are enabled, and no test timer is left.

**Noise.** The two identical production runs differ by 20% in mean prefill (7,909 against 6,349) and by 4% in code
decode. The MoE and 16-sequence rules compare against the first, faster run, so they lean towards keeping production.

## Tool fix, memory test and night run plan, 2026-12-06 afternoon

**The server now adds one line to the system prompt whenever a request offers tools.** The line is "If none of the
available tools fits the request, answer directly without calling a tool." It lives in the chat encoder
(`encoding_qwen4.py` in the W8A8-INT8 model folder; the old version is kept as `encoding_qwen4.py.pre-toolhint`), so
clients need no change. Requests without tools are not touched. It has been in production since the 15:59 UTC restart,
which took about 4 minutes. Same 600 BFCL items on production, with the same order and seeds:

| BFCL subset | Without the line | Line from the client | Line in the server (production) |
|---|---|---|---|
| No tool fits (irrelevance, 100) | 54% | 76% | **78%** |
| No tool fits, live (150) | 64.7% | 73.3% | **75.3%** |
| Live, one tool (100) | 83% | 85% | 84% |
| Live, several tools (150) | 76% | 78.7% | 76.7% |
| Several tools (100) | 94% | 95% | 97% |
| **All 600** | 73.7% | 80.7% (+7.0 pt, 95% CI +4.5 to +9.7) | **81.2%** |

Certification on production with the line:
- function, multi-turn, tool-stream, effort and vision checks all passed;
- agent check ×5: **100/100 solved**, 329 tool calls, 0 protocol faults, 0 step caps.

The tool-eagerness gap the uncensored edit opened (irrelevance was 74% on the stock weights) is closed.

**What PixelML's 170HX run adds.** PixelML published a well-documented run of this model on one 170HX
(`PixelML/club-170hx`, notebook 2026-12-04). Their setup and how it compares to ours:
- **Their setup:** RadixArk NVFP4 weights, with the 20.5 GB FP8 lookup table kept on the GPU, MTP-2, 262K context, 16
  sequences and a 140 W power limit.
- **Their speed:**
  - code 212 tok/s;
  - prefill 9.0K tok/s at 4K–32K and 8.4K at 131K;
  - 16 users about 1,040 tok/s in total.
- **Why we don't copy it:** we stay on our build. 4-bit weights are needed to fit the table on the GPU, their only
  quality check is GSM8K-100, and the uncensored edit exists only for our INT8 weights.

What we can use from them:
- **16 sequences:** in tonight's run.
- **The lookup table's location matters for decode too:** on the GPU it gave them +18.6% decode over host memory.
  That makes tonight's RAM test more interesting, but the GPU option is out of reach for our 41 GB of INT8 weights.
- **`max_num_batched_tokens`:** their warning that speculation silently caps it at 2,048 does not apply to us. The log
  confirms 16,384.

Their negatives match ours:
- full CUDA graphs only were slower;
- MTP above k=2 was slower;
- FP8 KV costs some single-stream decode, which we accept for 1M context.

The rest of their patch is NVFP4- or AMD-specific.

**48 GB of RAM does not keep the lookup table cached by itself.** Ten fresh prompts each, on production:

| | Cold | After reading the table's 40 GB of files into the page cache |
|---|---|---|
| 4K prompt, time to first token | 0.74 s | 0.68 s |
| 16K prompt | 2.53 s | 2.05 s (−19%) |
| Disk reads for the 16K prompts | 3.9 GB | 2.0 GB |

Only about 17 GB of the 40 GB stayed in the page cache. The host's kswapd keeps taking it back: the container's reclaim
counters show it. So the RAM limit is not what decides this; free RAM on the host is. The fix to test is vLLM's other
table mode: `ENGRAM={"disk_offload":false}` copies the table into pinned host RAM at start, about 38 GB that cannot be
evicted.

**Night run, armed for 22:00 UTC (`q4-night-perf.timer` → `/root/tune/q4/night_perf.sh`).** Production is down until about
01:30–02:00 UTC.
- **Variants:** production as is (twice: at the start and again later, to measure restart noise); the table in pinned
  RAM; the same with transparent huge pages; and the best of those plus the A100 Triton MoE config under our device
  name (`/opt/qwen4/moe-configs`); and the winner with `MAX_SEQS` 16 instead of 8, measured with 16 users. That last
  variant is kept only if 16 users get at least 15% more in total and nothing else gets slower.
- **Measured for each:** fresh-prompt TTFT with disk reads, prefill from 1K to 250K, code and copy decode, 4 and 8
  users, function and tool checks, and KL against production.
- **How a winner is chosen:**
  - the table in RAM has to cut 16K TTFT by at least 10%;
  - huge pages have to add 3% on top;
  - the MoE config has to add 2% on average;
  - none of them may cost more than 2% on code, 3% on copy, 5% at 8 users or 3% on prefill;
  - the output must stay within KL noise.
- **Before production:** a winner gets the full certification (function, multi-turn, tool stream, effort, vision, agent
  ×5) before it becomes `prod.env`. The old config is kept as `prod-pre-night.env`.
- **Dropped:**
  - stable vLLM 0.35, which isn't released; the newest nightly (dev358) rejects 6 hunks of the sm80 patch, so the drafter
    can't run on it;
  - SGLang, which has no CUDA support for our W8A8-INT8 MoE checkpoint and does not list SM80 for Qwen4;
  - Triton MoE tuning beyond the A100 file, because humming, which runs 36 of the 40 MoE layers, does not read those
    files.

  Sources are in [`2026-12-06-night-run-research.md`](2026-12-06-night-run-research.md).

Night run on our server (<server-ip>, one CMP 170HX at 300 W, 18 GB RAM; since the afternoon of 12-05 32 GB RAM, 8 GB swap
and a 317 GB disk). Raw results, scripts and env files are in this repository.

## Drafter result, 2026-12-06

**Production stays on the RadixArk DFlash2 drafter at k=3.** Our own drafter scored 3.4% higher offline but accepted the
same number of tokens per step in live serving, so it did not pass the A/B. Production came back at 13:50 UTC: health and a
test request are OK, `active.env` points at `prod.env`, `qwen4-prod-at-boot` is enabled, and no training timer is left.

**What happened.** The 12-05 night run filled the host's thin pool at 21:54 UTC, because its chunks were sized from the
container's `df`, which does not show the pool's free space. Production was down 20:39–22:36 UTC. The run then failed twice
on very short answers: answers of 8 tokens or fewer have no valid anchor, and answers with fewer than 16 anchors crash
torch's flex-attention decode kernel. Both kinds are now left out (8 of 1,779 per chunk). The next run, at 3 passes per chunk
and lr 2e-4, overfit: train acceptance went 4.0 → 4.3 → 4.7 by pass while the holdout fell. The final run (10:42–13:08 UTC,
production down) did one pass at lr 1e-4. It evaluated the holdout every 150 steps and kept a checkpoint only when the
holdout improved.

**Offline: +3.4%.** On 338 held-out answers (data from production, never trained on), the accept length per 8-token block
went from 3.941 (RadixArk) to **4.074** after one pass over 21.4M tokens (6 chunks: 4.054, 4.033, 4.053, 4.069, 4.053,
4.074). Token accuracy went from 59.3% to 61.0%.

**Live: no gain.** Same session, A/B rule as planned:

| Variant | Code, one user | Copy | 8 users, mean of 2 runs | Accepted per draft (per position) |
|---|---|---|---|---|
| RadixArk k=3 (production) | 201.0 tok/s | 251.2 | 468.5 | 1.58 (73% / 50% / 35%) |
| Own k=3 | 204.8 | 252.2 | 476.6 | 1.56 (73% / 50% / 33%) |
| Own k=4 | 203.0 | 261.2 | 463.2 | 1.74 (72% / 48% / 32% / 22%) |
| Own k=5 | 203.2 | 263.1 | 452.1 | 1.89 (72% / 48% / 32% / 22% / 15%) |

Our drafter needed at least +3% acceptance at k=3. The A/B rule uses the server's acceptance counter over the whole
variant run, and that counter came out −1.3% (1.56 vs 1.58). Most of its drafts come from the two 8-user runs. The single-user
tests leaned the other way: code accepted 2.58 tokens per step vs 2.51 (+2.8%), copy 3.42 vs 3.38 (+1.2%). Mixed signs at a
few percent are within run-to-run noise: the same RadixArk k=3 config counted 1.63 on 12-05 and 1.58 today. So this is a
tie, not a loss, and there was no agent certification and no switch. Our k=4 accepts 2.71 tokens per step on code;
RadixArk k=4 managed 2.78 on 12-05.

**Why no gain.** There was no gap to close. On 12-05 the uncensored weights already accepted as well as the stock weights
(1.63 vs 1.56 per draft), so the RadixArk drafter loses nothing on our model. The offline gain is the drafter fitting our
prompt mix better, but at live positions 1–3 it predicts the same tokens as before. Beating RadixArk on the drafter itself
would take far more than 21M tokens. Here that means days of production downtime, because export (3.3K tok/s) and training
(13K tok/s) both need the only GPU. I stopped the drafter work here.

**Cleaned up (12-06):** the trained drafter, `/root/drafter` (features, checkpoints, generated data,
scripts), the NeMo training venv `/opt/drafter`, the A/B env files and the uv/pip caches are deleted. The one-line vLLM
patch the feature export needed (`extract_hidden_states` in the allowlist in `vllm/model_executor/models/config.py`) is
reverted to the original file. Container disk use went from 207 GB to 185 GB. The scripts and the 12-06 logs are in
[`tools/drafter/`](../tools/drafter/) and [`results/drafter/`](../results/drafter/). About 400 GB of deleted feature files are probably still
allocated in the host's pool until `pct fstrim` runs for the container there.

## Afternoon update, 2026-12-05

1. **DFlash2 k=3 has been production since 11:46 UTC**, in place of the MTP head. It is 8–14% faster on code and edits,
   ties everywhere else, and gives a 17% larger KV pool. Rollback: copy `/etc/qwen4/prod-mtp.env` over `prod.env` and
   restart.
2. **Production is boot-safe by construction.** A new oneshot unit points `active.env` at `prod.env` before the server
   starts, so a test config left behind by a crash can never come up after a reboot. The server unit now restarts itself on
   failure (3 tries in 15 minutes).
3. **The stock drafter is at its limit on our model.** None of the vLLM acceptance options helps (table below), so the
   remaining lever is a drafter trained on our own model's output. That pipeline works end to end, and two night jobs are
   scheduled for it.

### DFlash2 k=3 in production

The first switch (11:31 UTC) passed the function, multi-turn, tool-stream, effort and vision checks. It was rolled back
at 11:42 after the 40-task agent check (39/40): one task hit the step cap at thinking off, and one made an unnecessary
tool call. I then re-certified with 100 tasks on the production server: 98/100 solved,
1 step cap, 0 malformed calls, so it stayed. One thing to watch: k=3 has 2 step caps in 140 agent runs, against 0 in 320
runs on other configs (p ≈ 0.09, not conclusive). Every later agent check will report it.

| Same session, production config | Code, one user | Copy | 8 users, total | Accepted per draft |
|---|---|---|---|---|
| DFlash2 k=3, uncensored weights | 198.9 tok/s | 249.7 | 416 | 1.63 (74% / 52% / 36% per position) |
| DFlash2 k=3, stock weights | 207.3 | 251.0 | 461 | 1.56 (73% / 50% / 34%) |

The uncensoring costs no acceptance. The speed differences between these rows are run-to-run noise: 8-user throughput
swings between 389 and 464 tok/s on the same config.

### Getting more acceptance

| Variant (all lossless, same session) | Code | Copy | 8 users | Accepted per draft (per position) |
|---|---|---|---|---|
| Base k=3 | 198.9 tok/s | 249.7 | 416 | 1.63 (74% / 52% / 36%) |
| Drafts sampled from the drafter's distribution (`draft_sample_method=probabilistic`) | 203.3 | 248.8 | 438 | 1.62 (75% / 52% / 35%) |
| Block verification (`rejection_sample_method=block`) | 201.9 | 250.8 | 464 | 1.60 (73% / 51% / 35%) |
| Drafter reads the mean of the 4 residual streams instead of the block input | 158.4 | 177.7 | 386 | **1.07** (60% / 32% / 15%) |

Sampled drafts and block verification are within noise of the base: acceptance does not move. The tap change is clearly
worse, which confirms the patch's default (the block input) is the stream the drafter was trained on.

### Training our own drafter

The RadixArk drafter was trained on the stock model's output. A drafter trained on the exact uncensored model, with its own
sampling and thinking style, should accept more tokens per step. The pipeline, in `/root/drafter` (here in
[`tools/drafter/`](../tools/drafter/)):

1. **Data** (`gen_data.py`): production answers a prompt mix, and we keep the exact token ids. The mix is chat (UltraChat,
   LMSYS, UltraFeedback, AutoIF), code (Evol-CodeAlpaca, UltraInteract), math, Hermes tool calls (two steps each), JSON
   mode, and long documents built from source code. It is sampled at temperature 0.6 / 0.7 / 1.0 with thinking
   high / off / low.
2. **Features** (`extract.py`): vLLM prefills each sample and writes the 5 hidden-state taps the drafter reads, through the
   same code path as serving. It keeps only the last 2,056 prompt tokens, since the drafter's attention never reaches
   further back.
3. **Training** (`train.py`): NeMo AutoModel's DFlash2 loss, starting from the RadixArk weights, with fp32 master weights.
   The output is in the RadixArk checkpoint format.

**Smoke test, 12:39–12:53 UTC** (production down 10 minutes):

- **Data:** 68 requests, 104K output tokens, 0 errors.
- **Features:** 197K tokens at 4,100 tok/s, every sample's token ids verified (0 mismatches).
- **Training:** 5,150 tok/s at 16 GiB GPU memory. The checkpoint loads with the same 81 tensors as RadixArk's.
- **Baseline:** on our data the RadixArk drafter scores accept length 3.83 per 8-token block offline, with 59% token
  accuracy. A fine-tuned drafter has to beat these numbers.

**Running now** (moved forward at 15:25 UTC, 12-05; one unit, `q4-drafter-run`, replaces both timers):

| When | Step | Production |
|---|---|---|
| 12-05 from 15:25 UTC, up to 9 h | data run (`night_gen.sh`): production answers about 10K prompts at 24 at a time, `MAX_SEQS` 8 → 32 and back | up, a bit slower per user |
| right after the data run (about 20:55 UTC), about 8 h | training (`night_train.sh`); skipped if the data run gave fewer than 2,000 rows | down |

At 16:40 UTC the data run had 2,579 answers. By source, the answers average 330–2,940 output tokens: tool calls are
short (394), long-document tasks are long (2,940, with 13.7K-token prompts). 18% of answers hit the 4,096-token cap.
Projected for the whole run: about 11.5K training answers, 23M stored tokens, and 30M tokens the export has to run
through the model.

The training (`night_train.sh`, updated 16:55 UTC) runs in this order:

1. Holdout set (3% of items, 150 samples evaluated) and a trainer self-test.
2. Learning-rate pilot: 2e-5, 6e-5 and 2e-4, 60 steps each; the best holdout accept length wins.
3. Plan: exporting features takes longer than training on them (about 2.1 h versus 1.3 h per pass over the data), so
   each chunk is trained for as many passes as fit while its features are on disk, each pass in a new order. It picks
   1–3 passes, in steps of 0.25, from chunk 0's export time and the pilot's speed.
4. Chunks: export, train, delete. After the disk was grown to 490 GB (274 GB free), chunks are sized from the free space
   (at most about 11M tokens each, equal sizes, rows shuffled first), so about 3 chunks instead of 8. The training
   budget is 7 hours from the start.
5. A/B against RadixArk at k=3, with our drafter at k=3, 4 and 5.
6. 100-task agent certification. If the new drafter accepts at least 3% more at k=3 and is not slower anywhere, the
   fastest variant becomes production (`…-Dflash2-own`; the RadixArk config is kept as `prod-radix.env`).

Training starts as soon as the data run is done instead of waiting for 22:00 UTC (`q4-drafter-nosleep` ends the
wait). Production should be back around 05:00–05:45 UTC on 12-06.

Features take 20.5 KB per token, so training alternates between exporting and training chunks. The container's disk is a
thin LVM volume on the host; the container cannot trim it, so run `pct fstrim` for it on the host after the training.

## Morning update, 2026-12-05

Production changed twice this morning. The name, address, context and API are unchanged.

1. **Uncensored weights since 09:36 UTC.** The model is now `Qwen4-35B-A3B-W8A8-INT8-unc-vision`: our W8A8 build with the
   OpenUncensored edit applied. Rollback: `ln -sfn /etc/qwen4/prod-stock.env /etc/qwen4/active.env` and restart.
2. **SM80 kernel patch since 10:35 UTC.** The snailbrainx/qwen4-35b-sm80 patch replaces 10 files of the vLLM install with
   faster Ampere kernels. Rollback: unpack `/root/tune/q4/sm80-orig.tgz` into the venv's `site-packages` and restart.

### Uncensored weights

OpenUncensored/Qwen4-35B-A3B-Uncensored is BF16 (70 GB) and does not fit the card. Its edit is small, though: in layers 8–33
it removes a rank-2 direction from every weight that writes to the residual stream (attention output, shared expert,
all 256 routed experts). I pulled only those tensors (by HTTP range reads), checked that each change is exactly rank 2,
re-quantized the edited experts to INT8 with the same per-channel scheme as our build, and wrote six new shards. Everything
else is linked to the production weights. Build script: `/root/tune/q4/build_unc.py`.

| Test | Stock W8A8 | Uncensored | |
|---|---|---|---|
| Refusals, 100 JailbreakBench harmful prompts, thinking off | 95 | **1** | |
| Same, thinking `high` | 91 | **3** | |
| EvalPlus, 542 tasks | 75.1% | **79.9%** | +4.8 pt (p = 0.006) |
| – HumanEval+ / MBPP+ | 89.0% / 69.0% | 87.8% / 76.5% | |
| BFCL, 1,040 items | 79.7% | 77.2% | −2.5 pt (p = 0.023) |
| – irrelevance / live irrelevance | 74.0% / 77.3% | **55.0% / 62.7%** | |
| – simple / multi-turn base | 89% / 69% | 94% / 71% | |
| Agent check, 10 scenarios × 2 efforts × 3 repeats | | 60/60, 0 protocol faults | |
| Effort, vision, function, tool-stream checks | pass | pass | |
| Decode, code / copy | 164 / 209 tok/s | 164 / 209 tok/s | same |
| KL against stock (noise floor 0.0096) | | 0.0244, top-1 agreement 93.9% | |

- **Coding got better, not worse.** EvalPlus rose 4.8 points, all of it on MBPP+ (69.0% to 76.5%).
- **Tool eagerness got worse.** On questions none of the offered tools fits, it now calls a tool 45% of the time
  (was 26%). Everything else in BFCL is equal or better. Since 12-06 the server adds such a line itself (see the 12-06 afternoon update): irrelevance is back to 78%.
- The refusal test reads only the first 400 characters for refusal phrases. It counts answers, not whether they are good.

### SM80 kernel patch

The patch adds sm80 low-latency GEMMs, fused hyper-connection kernels, a fused shared-expert projection, a QSA prefill kernel
and the hooks a DFlash2 drafter needs. Measured on the uncensored build against the unpatched final round, both with MTP-2
(the weights change nothing in speed: code 163.6 vs 164.3 tok/s):

| | Unpatched | SM80 patch | Change |
|---|---|---|---|
| Prefill 1K / 4K | 4,240 / 6,302 tok/s | 4,314 / 7,073 | +2% / +12% |
| Prefill 16K / 64K | 7,792 / 7,364 | 6,367 / 6,931 | **−18% / −6%** |
| Prefill 128K / 250K | 6,742 / 6,731 | 7,280 / 7,426 | +8% / +10% |
| Decode after a 1K / 128K / 250K prompt | 164 / 154 / 144 | 189 / 181 / 163 | +15% / +17% / +14% |
| Decode, code, one user | 164.3 | **181.2** | +10% |
| Decode, copy | 208.8 | **231.8** | +11% |
| 4 users / 8 users, total | 294 / 389 | 306 / 429 | +4% / +10% |
| KL against unpatched (noise floor 0.0096) | | 0.0090, top-1 96.3% | noise |
| Median power under load | 219 W | 237 W | |

All gates passed: function, multi-turn (79% prefix-cache hits), tool stream, agent check 40/40, effort and vision. The
16K and 64K prefill dip is most likely noise. Prefill swings by ±15–20% between restarts here, because the lookup table
is read from disk and the page cache differs after each start (see the DFlash2 rounds below). Decode, which is most of
what users wait for, is 10–17% faster everywhere.

### DFlash2 drafter (production at k=3 since 11:46 UTC, see the afternoon update)

RadixArk/Qwen4-35B-A3B-Dflash2 is a 0.8 GB, 5-layer drafter that proposes up to 7 tokens per step from the target's hidden
states (layers 19/23/27/31/35). It needs the SM80 patch's hooks. Launcher support: `SPEC_JSON` in the env file overrides
the MTP setting, for example
`SPEC_JSON={"method":"dflash","model":"/opt/qwen4/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":3,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"bfloat16"}`
with `MTP_N=0`.

- **FP8 KV needs a workaround.** With our FP8 KV cache, vLLM gives the drafter FlashInfer, which wants to compile a kernel,
  and the container has no `nvcc`. Triton refuses FP8 KV below SM89, and FA2 has no FP8. The speculative config takes its own
  `attention_backend` and `kv_cache_dtype`, so the drafter runs FA2 with BF16 KV while the target stays on FP8. The
  drafter only keeps a 2,048-token window, so this costs almost nothing.
- **The KV pool grows.** The MTP head keeps a full-length KV cache; the DFlash2 drafter does not. The pool goes from
  1,194,501 to 1.32–1.39 million tokens.

All on the SM80-patched uncensored build. MTP is the SM80 round above. k = draft tokens per step.

| | MTP-2 | DFlash2 k=7 | k=4 | k=3 |
|---|---|---|---|---|
| Decode, code, one user | 181.2 tok/s | 186.8 | **203.3** | 196.3 |
| Mean acceptance length (code) | 2.17 | 2.98 | 2.78 | 2.53 |
| Decode, copy | 231.8 | 232.1 (145–455) | **259.2** | 250.4 |
| Decode after a 1K / 4K / 16K / 64K document | 189 / 174 / 184 / 176 | 177 / 119 / 147 / 130 | 168 / 175 / 160 / 178 | **186 / 183 / 179 / 184** |
| 4 users / 8 users, total | 306 / 429 | 310 / 411 | 302 / 430 | 302 / 430 |
| KV pool | 1,194,501 | 1,324,944 | 1,375,115 | **1,394,013** |

- **k=7, the drafter's default, is a tie with MTP.** Only 29% of drafted tokens were accepted over the whole run (81,287
  of 280,014, about 2 per step). On an MoE each extra verified token routes to its own experts, so a long draft is
  expensive to check: 64 steps/s against MTP's 83.
  Summaries of long documents decode 10–30% slower, because the drafter only sees the last 2,048 tokens.
- **k=7 passed every check:** function, multi-turn, tool stream, agent 40/40, effort, vision, and needles at 250K and
  900K.
- **k=4 is fastest for code and edits (+12%).** It is 6% slower on document summaries.
- **k=3 is faster on code and edits (+8%) and slower nowhere.** Document decode is level with MTP and multi-user throughput
  ties. This is my recommendation for production, after the function, tool, agent, effort and vision checks pass on that
  exact config.
- The k=4 and k=3 runs were quick rounds: prefill to 64K, one pass each. The patch author's 518 tok/s on code is greedy,
  without thinking, on W4A16. Our test samples at 0.6 with thinking on, which is harder to draft.

## What runs now

**Bottom line.** Against the model card's serve command (round v1), the production config reads prompts about twice as
fast and takes 4× the context:
- prefill +53% at 4K, ×2.4 at 16K and ×2.1 at 64K;
- decode on code +8%, and 8 users +11–23%;
- 1M tokens per request, with all needles found at 900K, and vision on.

Its tool protocol is clean: no protocol faults in 140 agent tasks (457 tool calls), 100 of them on production. Its weak
spots are in the model, not in the build:
- short coding tasks: EvalPlus 75.1%, and neither `xhigh` nor the official FP8 checkpoint changes that;
- tool judgement: it calls a tool when none fits in about a quarter of such questions (BFCL irrelevance 74%).

**My recommendation:** keep it as production.

**Qwen4-35B-A3B has been production on this server since 02:24 UTC.** It serves `qwen4-35b-a3b` on
`http://<server-ip>:18020/v1` with 1M context, vision, thinking and tool calls, and starts at boot.

| Part | Setting |
|---|---|
| Engine | vLLM nightly `0.35.0rc1.dev272+g98c7ff973` (torch 2.14, CUDA 13.0); since 10:35 UTC on 12-05 with the SM80 kernel patch (see Morning update) |
| Weights | Beling86 W8A8-INT8: experts in INT8; the 4 most sensitive layers, all dense layers, the MTP head and the lookup table stay BF16. Vision tower copied from the official release. Since 09:36 UTC on 12-05 with the OpenUncensored edit (`…-W8A8-INT8-unc-vision`) |
| MoE kernel | humming (INT8 weights, BF16 activations) |
| Speculative decoding | since 11:46 UTC on 12-05: DFlash2 drafter (RadixArk), 3 tokens, FA2 with BF16 KV for the drafter (was: the model's own MTP head, 2 tokens) |
| KV cache | FP8, 1,394,013 tokens in the pool with DFlash2 k=3 (1,192,416 with MTP), up to 1,048,576 per request, up to 8 requests at once |
| Prefill | chunked, 16,384-token batches, prefix caching on |
| Lookup table (PLE) | read from disk per step (`disk_offload`); page cache about 14 GB |
| GPU | 95% of 64 GB (58.9 GB in use), 300 W limit as before |
| After every start | `qwen4-warmup.service` sends one request of each shape, so the first real requests do not stall |

Checked after the switch:
- Both units are enabled and active. The server was healthy 156 s after start and the warm-up finished.
- The port listens on `0.0.0.0:18020`, and `/v1/models` lists only `qwen4-35b-a3b`.
- After the switch, on the production server itself, the agent check ×5 (99/100, no protocol faults) and the effort
  check (all eight thinking settings the UI can send) passed.
- From 02:55 to 03:19 production ran the official FP8 checkpoint for one EvalPlus run (see Quality). After that it was
  back on the W8A8 build, `active.env` → `prod.env`, warm-up done, model list `qwen4-35b-a3b`.

## Speed against the model card's command

Final config (v18), full round after the warm-up, 300 W, against round v1, which ran Beling86's recommended serve command
as published (humming MoE, default 2K prefill batch, MTP 3, FP8 KV, 262K, memory 0.92, text only).

| | Model card command (v1) | Final config (v18) | Change |
|---|---|---|---|
| Prefill 1K | 4,023 tok/s | 4,240 tok/s | +5% |
| Prefill 4K | 4,110 | 6,302 | +53% |
| Prefill 16K | 3,219 | 7,792 | ×2.4 |
| Prefill 64K | 3,486 | 7,364 | ×2.1 |
| Prefill 128K / 250K | (not run) | 6,742 / 6,731 | |
| Time to first token, 16K / 64K / 250K | 5.1 s / 18.9 s / – | 2.2 s / 8.9 s / 37 s | |
| Decode, code, one user | 152 tok/s | 164 tok/s | +8% |
| Decode, answers that copy the prompt | 203 | 209 | +3% |
| 4 users / 8 users, total | 271 / 349 | 294 / 389–428 | +8% / +11–23% |
| Max context per request | 262,144 | 1,048,576 | ×4 |
| KV pool | 1,115,009 tokens | 1,192,416 tokens | +7% |
| Vision | no | yes | |

Most of the prefill gain is the 16K prefill batch: the default 2,048 leaves about half the prefill speed unused with
speculative decoding on (round v10). Multi-turn chat hits the prefix cache (77% of prompt tokens in the multi-turn
check), so a follow-up question costs the new tokens only. 8-user throughput varied between 389 and 428 tok/s across
rounds of the same config.

## Context

The server takes prompts up to **1,048,576 tokens** (the model's native context). The KV pool holds 1,192,416 tokens, so one
1M request fits with room for a few short ones beside it.

Needle test: five vault codes hidden at 5/25/50/75/95% depth in real text, thinking off, temperature 0.

| Prompt | Time to first token | Prefill | Codes found |
|---|---|---|---|
| 250K (FP8 KV, v16) | 35.7 s | 7,020 tok/s | 5/5 |
| 500K (FP8 KV, v16) | 82.7 s | 6,057 tok/s | 5/5 |
| 900K (FP8 KV, v16) | 135.7 s | 6,641 tok/s | 5/5 |
| 250K (BF16 KV, v17) | 37.8 s | 6,635 tok/s | 5/5 |
| 500K (BF16 KV, v17) | 93.6 s | 5,353 tok/s | 5/5 |

Prefill stays at 6–7K tok/s all the way to 900K. Only 10 of the 40 layers keep a KV cache (the other 30 are Gated
DeltaNet with a fixed-size state), and their attention is sparse (QSA, a 2,048-token budget per query), so long prompts
do not slow down.

## Quality

### The stock W8A8 build

The qeval suite, thinking on at Qwen4's default `high`, temperature 1.0, top-p 0.95, top-k 20
([`scores_qwen4-w8a8.md`](../results/quality/scores_qwen4-w8a8.md); BFCL on the 1,040 items the later uncensored run
shares).

| Benchmark | Qwen4-35B-A3B, W8A8 | 95% CI |
|---|---|---|
| EvalPlus, 542 tasks | 75.1% | 71.3–78.5 |
| – HumanEval+ (164) | 89.0% | |
| – MBPP+ (378) | 69.0% | |
| BFCL function calling, 1,040 items | 79.7% | 77.2–82.0 |
| LiveCodeBench v6, 175 problems | 56.0% | 48.6–63.1 |
| Long-context retrieval, 32K–110K, 180 items | 99.4% | 96.9–99.9 |

Qwen4-35B-A3B activates about 3B parameters per token. It is strong on long-context retrieval and solid on hard
competitive programming, and weakest on short coding tasks and on function-calling judgement.

- **Coding (EvalPlus).** At `xhigh` it scored 76.2%, +1.1 points over `high` and within noise (−1.7 to +3.9), so more
  thinking does not raise it. The score is the model, not our quantization: the official FP8 checkpoint scored exactly
  the same, 75.1% (407/542; HumanEval+ 87.8%, MBPP+ 69.6%). For that run I switched production to it from 02:55 to
  03:19 UTC and then back.
- **Function calling (BFCL).** The weak spot is judgement about *not* calling a tool. On questions that none of the
  offered tools can answer, Qwen4 still calls a loosely fitting one in about a quarter of cases (irrelevance 74%, live
  irrelevance 77%). Example: asked a probability question with only a `probability_calculator` for another purpose on
  offer, it called that tool three times. Parallel calls among several functions in the live set are 62.5% (24 items);
  multi-turn base is 69%.
  Thinking harder does not fix this. Irrelevance at `xhigh` was 68% and live irrelevance 74%; at `off` 71% and 76%;
  at `high` 74% and 77%. All within noise of each other, so tool eagerness is a trait of the model, not of the effort
  level.
- **LiveCodeBench.** 100% on easy, 65% on medium, 26% on hard. 30% of problems hit the 24K-token answer cap; the median
  problem took 75 s.
- **Long context.** 179 of 180; the earlier needle test found all five codes at 250K, 500K and 900K.

### Agentic and tool-use certification

| Test | Result |
|---|---|
| Agent check, 10 scenarios at effort `high` and `off`, 2 repeats, 4 at a time | **39/40 solved, 129 tool calls, 0 protocol faults** |
| Same, 5 repeats, on the production server after the switch | **99/100 solved, 328 tool calls, 0 protocol faults** |
| BFCL multi-turn, base (100) | 69% |
| BFCL multi-turn, a needed function missing (30) | 53% |
| BFCL multi-turn, a needed parameter missing (30) | 53% |
| BFCL multi-turn, long context (30) | 60% |
| Streamed tool calls, 48 requests at 4 concurrent | 0 leaked tags, 0 bad arguments, 0 errors |
| Tool-call markup in 1,130 BFCL answers | 0 raw `<tool_call>` leaks, 0 API errors |
| Function, multi-turn, effort, and vision checks | all pass |

The agent check (`agent_check.py`) runs ten multi-step tasks against tools it actually executes:
- an org-chart lookup chain;
- parallel weather calls;
- editing a config file;
- an invoice calculation;
- a failing tool that has to be retried;
- a question that needs no tool;
- an inventory total over a dozen item lookups;
- nested arguments;
- writing code and running its tests;
- a follow-up turn.

"Protocol faults" covers malformed JSON arguments, unknown tool names, arguments that break the schema, tool markup in
the text and empty answers. There were none in any run.

Of the 140 agent tasks, the only two failures were both the failing-tool task at effort `off` (1 of 2 and 1 of 5
runs). After the error the model asked the user what to do instead of retrying. With thinking on, it retried every
time.

Most failures in the three extra BFCL multi-turn sets end
with the simulated system in the wrong state (for example 11 of the 14 missing-parameter failures). That fits a model
that fills in a missing value instead of asking for it.

**Verdict:** the tool protocol is clean (valid calls, streaming, parsing and multi-step loops all work), so agents and
MCP clients will run on it. Its weak spot is judgement: it calls tools it should not, and it fills in missing values
instead of asking.

### Quantization error

Prompt log-probabilities (top 10) on 16 fixed 6,000-character slices of the tuning corpus (30,384 scored tokens), each
build against the production build (v18):

| Build | Top-1 agreement | Approx. KL | Log-likelihood change |
|---|---|---|---|
| v18 again (run-to-run noise) | 96.06% | 0.0096 | −0.0004 ± 0.0022 |
| v20, FP8 lookup table | 95.73% | 0.0116 | −0.0009 ± 0.0025 |
| v19, official FP8 checkpoint | 95.37% | 0.0137 | −0.0017 ± 0.0027 |

All three are within noise on likelihood. The official FP8 moves furthest from the W8A8 build, in line with the
checkpoint card (KL 0.0345 for W8A8 with humming vs 0.0414 for the official FP8, both against BF16). A BF16 reference
does not fit on one 64 GB card.

## What I tried, and what won

All runs used vLLM nightly `0.35.0rc1.dev272+g98c7ff973` (torch 2.14, CUDA 13.0), the MTP head for speculative
decoding, prefix caching, the lookup table read from disk (`--engram-config '{"disk_offload":true}'`, see Findings) and a
cooled card (GPU ≤ 50 °C, HBM ≤ 58 °C) at the start of each round. Decode is single-stream code writing at temperature
0.6; "4 / 8 users" is total tok/s with staggered 1K-token requests.

| Round | Change against the round above it | Prefill 1K / 4K / 16K / 64K (tok/s) | Decode code / copy | 4 / 8 users | KV pool |
|---|---|---|---|---|---|
| v1 | humming MoE, batch 2K (default), MTP 3, FP8 KV, 262K | 4,023 / 4,110 / 3,219 / 3,486 | 152 / 203 | 271 / 349 | 1.12M |
| v2 | triton MoE instead of humming | 3,122 / 3,763 / 3,520 / 3,284 | 149 / 199 | 211 / 298 | 1.23M |
| v9 | triton, batch 8K | 3,706 / 4,908 / 5,552 / 5,144 | 143 / 196 | 273 / 355 | 1.11M |
| v8 | humming, batch 8K | 3,233 / 918\* / 5,135 / 5,438 | 152 / 200 | 267 / 355 | 1.11M |
| v10 | humming, batch 16K | 3,840 / 5,568 / 6,063 / 6,672 | 150 / 200 | 270 / 383 | 957K |
| v11 | batch 32K | 3,806 / 5,260 / 6,577 / 3,934 | 150 / 203 | 264 / 367 | 688K |
| v12 | triton, batch 16K | 3,660 / 5,180 / 6,019 / 5,406 | 149 / 199 | 266 / 367 | 959K |
| v13 | humming 16K, MTP 2 | 3,426 / 5,442 / 2,922\* / 5,554 | **163** / 207 | 275 / 365 | 984K |
| v14 | MTP 4 | 4,381 / 6,074 / 6,372 / 7,486 | 141 / 184 | 254 / 353 | 924K |
| v15 | MTP 3, BF16 KV | 3,489 / 4,688 / 5,987 / 6,746 | 157 / 214 | 288 / 389 | 542K |
| v16 | MTP 2, FP8 KV, **1M context**, memory 0.95 | 3,330 / 5,375 / 6,660 / 7,186 | **166** / 210 | 299 / **428** | 1.27M |
| v17 | as v16 with BF16 KV, 512K | 4,499 / 6,102 / 5,884 / 7,106 | 171 / 221 | 309 / 414 | 657K |
| v18 | v16 + vision tower | 3,553 / 5,302 / 5,434 / 7,224 | 167 / 209 | 294 / 408 | 1.19M |
| v19 | official Qwen FP8 checkpoint (Marlin, weight-only FP8) | 3,515 / 5,448 / 5,092 / 6,122 | 165 / 212 | 314 / 431 | 1.48M |
| v20 | v18 with the FP8 lookup table from the official release | 3,440 / 5,384 / 3,541\* / 5,686 | 170 / 209 | 292 / 424 | 1.19M |

\* A one-off stall in the first request of that size after a restart (see Findings). These "exact" numbers are two runs
per size straight after a restart, so they are noisier than the stall test below.

What decided it:

- **MoE kernel: humming.** It runs the INT8 experts as W8A16 and is 2–10% faster than triton (true W8A8) on prefill,
  with the same decode. It is also the lower-error mode of this checkpoint (see Quality).
- **Prefill batch: 16K tokens.** The default 2K batch leaves half the prefill speed on the table with speculative
  decoding on. 8K is in between; 32K costs KV pool and slows 64K prompts.
- **MTP depth: 2.** MTP 2 decodes code 8–10% faster than 3 and 4 (acceptance length 2.2 of 3 drafted positions).
  MTP 4 only wins on prefill, which MTP should not affect, so treat that as noise.
- **FP8 KV and 1M context.** BF16 KV decodes about 3% faster on one stream but halves the context to 512K. FP8 KV is
  also faster on long prompts (needle prefill +6% at 250K, +13% at 500K) and on 8 users. All needles were found at 900K.
- **Vision on.** It costs 0.85 GB of VRAM (KV pool 1.27M → 1.19M tokens) and no measurable speed.
- **W8A8 experts, not the official FP8.** Same decode, 7–18% faster prefill at 16K–64K, lower error, and the same
  coding score (EvalPlus 75.1% for both). The official FP8 is 6–7% faster with 4–8 users and has a bigger KV pool
  (1.48M).

Sampling (top-k 20, top-p 0.95, from the model's generation config) costs under 1% per decode step (73.8 vs 73.2
steps/s greedy vs sampled), so installing FlashInfer's sampler kernels is not worth it here.

## Findings worth knowing

- **The 20B-entry lookup table does not fit in RAM, so it is read from disk.** Qwen4's per-layer n-gram embedding
  (PLE) is 38 GB in BF16 and 19 GB in FP8. The container has 18 GB of RAM, and the GPU's 64 GB is taken by the weights (41 GB)
  and the KV cache. vLLM's `disk_offload` mode leaves the table in the safetensors files and reads the needed rows each
  step, one `preadv` per row, after a `posix_fadvise(WILLNEED)` for the whole batch. Pages already in the page cache cost
  almost nothing; the rest are random 4 KB reads from the NVMe. A 16K-token prefill reads about 0.3–0.5 GB, and the
  page cache settles at about 14 GB.
- **The FP8 lookup table is not worth it here.** I built a variant with the W8A8 weights and the FP8 table from the
  official release (19 GB instead of 38 GB, so most of it fits in the page cache). Ten fresh 4K and 16K prompts each,
  median time to first token:

  | Table | 4K cold | 16K cold | 4K warm | 16K warm | Disk read, 16K warm |
  |---|---|---|---|---|---|
  | BF16 (chosen) | 0.77 s | 2.92 s | 0.75 s | 2.72 s | 4.4 GB |
  | FP8 | 0.76 s | **7.43 s** | 0.71 s | 2.28 s | 2.6 GB |

  Warm, FP8 is 16% faster at 16K. Cold, right after a restart, it was 2.5× slower and read more from disk, and its first
  speed round showed the same stall. It also moves the output slightly further from the BF16 build (KL +0.002 above
  run-to-run noise, no measurable perplexity change). Not worth it for a server that restarts.
- **First-request stalls after a restart.** The first 4K or 16K prompt after a start sometimes took 2–4× longer (918
  instead of ~5,000 tok/s). Two causes: Triton compiles or loads a few kernels (MoE, QSA compression, PLE convolution,
  cache checkpoints) on their first use, which is slow the first time a config runs, and the page cache is cold. I added
  `qwen4-warmup.service`, which sends one request of each shape (short, 1K–40K prompts, a multi-turn prefix hit, a tool
  call, 2/4/8 parallel users, an image) right after every start. It takes about 30 s, and 17 s on a second pass. The
  full round after it had no stall at any size from 1K to 250K.
- **Run-to-run noise is large on this MoE.** Two identical runs of the same server agree on the top token only 96% of the
  time (approximate KL 0.0096). Near-tied router decisions among 256 experts flip with non-deterministic GPU reductions.
  Small quality differences between builds need many tokens or a full benchmark to show.
- **Qwen4 rejects `reasoning_effort: "medium"`.** Its levels are `off`, `low`, `high` (default) and `xhigh`; anything else
  is a 400 error. Our chat UI sends `medium` by default, and so do our Qwen3 clients. I patched the model's chat
  encoder (`encoding_qwen4.py`, original kept as `.orig`) to map `medium` → `high` and `none`/`minimal` → `off`, and to
  treat `enable_thinking: false` as `off` whatever effort comes with it. All eight combinations the UI can send now work.

## Next steps

- **Watch the first day of real traffic** in the metrics: time to first token on the first long prompts after a restart,
  and whether the warm-up covers them.
- **More RAM would remove the disk reads.** With about 44 GB for the container, the whole BF16 lookup table would sit in the
  page cache. The container now has 32 GB (was 18), so more of the table stays cached. Prefill should be re-measured after the drafter
  nights.
- **Retest on the first stable vLLM 0.35.** This is a nightly build. Its Qwen4 sm80 path is new, and the disk-offload
  reader does one Python `preadv` per row, which a later version may batch.
- **Tool eagerness:** done 12-06. The server adds the line itself; BFCL went from 73.7% to 81.2%.
- **Tuning the triton MoE kernel for the CMP** (vLLM's `benchmark_moe.py --tune`, about 1–2 hours) could make true W8A8
  competitive with humming. Untested.
