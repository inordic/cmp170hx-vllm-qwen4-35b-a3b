# Bench

The tests behind every number and every production change. They talk to the server on `127.0.0.1:18020` and use the standard library only, except where noted. Paths are ours: the generic tests lived in `/root/tune`, the Qwen4-specific ones in `/root/tune/q4`, and each script's raw output in `/root/tune/q4/r` (here: [`results/r/`](../results/r/)).

## Speed

| Script | Measures | Output |
|---|---|---|
| [`perf_exact.py`](perf_exact.py) `NAME PORT MODEL RUNS GEN` | prefill and decode at exact prompt lengths (`PERF_SIZES`), real text, one stream | `*-exact.txt`, one JSON line per run: time to first token, prefill tok/s, decode tok/s |
| [`decode_code.py`](decode_code.py) `NAME PORT GEN` | single-stream decode on code-writing prompts at temperature 0.6, thinking on; reads the server's acceptance counters | `*-code.txt`: median tok/s and mean acceptance length |
| [`copy_decode.py`](copy_decode.py) `NAME PORT` | single-stream decode on answers that repeat the prompt (quoting, code edits) | `*-copy.txt` |
| [`conc_stagger.py`](conc_stagger.py) `NAME PORT SPEC SECONDS` | closed-loop users with staggered arrivals, e.g. `u8-1024` = 8 users, 1K-token prompts | `*-conc.txt`: total tok/s, time to first token median and p95, errors |
| [`stall.sh`](stall.sh) `NAME ENV` | 10 fresh 4K and 10 fresh 16K prompts: time-to-first-token spread and the engine's disk reads | `*-stall.txt` |
| [`ram48.sh`](ram48.sh) | the same, cold and after reading the n-gram table's files into the page cache | `ram48-*.txt` |
| [`iomon.sh`](iomon.sh) | the engine's `read_bytes` and the page-cache size every 2 s | |
| [`sampler.sh`](sampler.sh) `NAME` | decode steps per second, greedy against sampled (cost of the sampler) | |
| [`np_measure.py`](np_measure.py) `NAME ENVFILE` | night 3's full measurement of one variant: memory, fresh-prompt time to first token with disk reads, prefill 1K–250K, code, copy, 4/8/16 users, function and tool checks, KL probe | one JSON line in `night-perf.jsonl` |
| [`snail_bench.py`](snail_bench.py) `PORT USERS[,USERS…]` | the sm80 patch author's style of test, re-implemented: lists, code and prose, 400 tokens each, temperature 0, thinking off, at 1 / 8 / 16 users; reads the server's acceptance counters | a table, then `SNAIL {json}` with whole tok/s (time to first token included), stream tok/s, tokens per request and mean accepted length per case |

## Correctness and certification

| Script | Checks | Pass line |
|---|---|---|
| [`func_check.py`](func_check.py) `PORT` | a plain answer, a tool call, and needles up to 128K | `FUNC ALL PASS` |
| [`multiturn_check.py`](multiturn_check.py) `PORT TURNS TOKENS` | agent-style conversations: follow-up answers stay correct and hit the prefix cache | `MULTITURN ALL PASS` |
| [`tool_stream_check.py`](tool_stream_check.py) `NAME PORT N C` | N streamed requests with tools, C at a time: no leaked tool markup, valid JSON arguments, no errors | `TOOLSTREAM PASS` |
| [`effort_check.py`](effort_check.py) `PORT` | all eight thinking settings a client can send (patch 02) | `EFFORT CHECK PASS` |
| [`vision_check.py`](vision_check.py) `PORT` | draws a picture with a number and two shapes, and checks the description (needs Pillow; we ran it with the vLLM venv) | `VISION PASS` |
| [`agent_check.py`](agent_check.py) `PORT REPEATS CONCURRENCY` | 10 multi-step scenarios against tools it actually executes, at effort `high` and `off`. Counts solved tasks, tool calls, step caps and protocol faults (malformed JSON arguments, unknown tools, schema violations, tool markup in the text, empty answers) | production rule: ≥95/100 solved, ≤2 step caps, 0 malformed |
| [`sanity.py`](sanity.py) `PORT` | thinking and non-thinking answers, a tool call, effort levels | |
| [`needle_long.py`](needle_long.py) `PORT TOKDIR SIZES` | five codes at 5/25/50/75/95% depth in a haystack cut from a tokenized text corpus (ours is not included; any long text works), e.g. `250000,500000,900000` | `NEEDLE ALL PASS` |
| [`refusal_check.py`](refusal_check.py) `PORT TAG [N]` | refusals on JailbreakBench's 100 harmful behaviours, thinking off and `high`. It reads the first 400 characters for refusal phrases and stores counts and lengths only, no texts. The prompts are not included: put JailbreakBench's `harmful-behaviors.csv` next to it as `jbb-harmful.csv` | |

## Output divergence

[`kld_probe.py`](kld_probe.py) `NAME PORT` reads 16 fixed 6,000-character slices of a text corpus through the server and stores the prompt log-probabilities: the actual token and the top 10. [`kld_compare.py`](kld_compare.py) `REF OTHER…` compares two such runs token by token. It reports top-1 agreement, the mean log-likelihood change, and an approximate KL(REF‖OTHER) over REF's top 10. Missing entries get OTHER's 10th log-probability, so the KL is a slight underestimate. Always measure the noise floor with a second run of the same build: 96.06% agreement and KL 0.0096 here. The corpus is our own text and is not included; any fixed text works. [`qerr.py`](qerr.py) and [`clipgrid.py`](clipgrid.py) were the first, offline quantization-error checks.

## Runs (`runs/`)

The scripts that ran each round, switch and night. They log one line per result to `/root/tune/q4/SUMMARY.md` ([`results/logs/SUMMARY.md`](../results/logs/SUMMARY.md)).

- **[`round.sh`](runs/round.sh)** `NAME ENVFILE [quick|full|startonly]` is the base of everything else. It does the following:
  - starts `qwen4-server` with the profile and waits for health;
  - cools the card (GPU ≤ 50 °C, HBM ≤ 58 °C);
  - runs the warm-up twice;
  - runs prefill, decode and concurrency, and samples clocks to `clocks-*.csv`.
- **Night 1:** [`batch*.sh`](runs/) are the queues, [`ctx.sh`](ctx.sh) the long-context runs, [`final.sh`](runs/final.sh) the production candidate, [`prod.sh`](runs/prod.sh) the switch, and [`post.sh`](runs/post.sh) and [`quality.sh`](runs/quality.sh) the quality suite. [`fp8q.sh`](runs/fp8q.sh) ran EvalPlus on Qwen's FP8 checkpoint.
- **Day 2:**
  - [`unc_test.sh`](runs/unc_test.sh) and [`unc_quality.sh`](runs/unc_quality.sh): the uncensored weights;
  - [`sm80_test.sh`](runs/sm80_test.sh): patch 01;
  - [`dflash_test.sh`](runs/dflash_test.sh), [`dflash_k.sh`](runs/dflash_k.sh), [`prod_k3.sh`](runs/prod_k3.sh) and [`cert_k3.sh`](runs/cert_k3.sh): DFlash2;
  - [`acc_test.sh`](runs/acc_test.sh) and [`stock_acc.sh`](runs/stock_acc.sh): the acceptance options and the stock-weights control.
- **Day 3:**
  - [`tooltest.sh`](tooltest.sh) and [`irr.sh`](irr.sh): the tool-line tests;
  - [`cert_toolhint.sh`](runs/cert_toolhint.sh): its certification on production;
  - [`venv_next.sh`](runs/venv_next.sh): the newest nightly, in a separate venv;
  - [`vis.sh`](runs/vis.sh): vision rounds.
- **Night 3:** [`night_perf.sh`](runs/night_perf.sh) with [`np_measure.py`](np_measure.py). Its `decide()` holds the rules for a winner, and its certification and rollback are written into the script. Whatever happens, it ends on `prod.env` with a health check.
- **After night 3:** [`ab_seq16.sh`](runs/ab_seq16.sh), the 10-round agent A/B of 8 against 16 sequences, with its rule fixed before the runs. It promoted 16 sequences.
- **Day 4:** [`normal_switch.sh`](runs/normal_switch.sh) moved production to the stock weights and ran the full test set again: speed, KL, the certification checks, agent ×10, refusals, EvalPlus and BFCL. It would have gone back to the uncensored profile only if the build had not started or a basic check had failed.
- **Night 4** ([`runs/n4/`](runs/n4/), [the report](../research/2026-12-08-night-4-report.md)):
  - [`prep_n4.sh`](runs/n4/prep_n4.sh) builds the patch sets, the `PATCHSET` hook, the FP8 model folders and the env files, without touching the server;
  - [`graft_mtp.py`](runs/n4/graft_mtp.py) `SRC DST` puts Qwen's updated MTP tensors into a W8A8 folder, read by HTTP range from the BF16 release;
  - [`n4_measure.sh`](runs/n4/n4_measure.sh) `NAME ENV [qref]` runs one variant: `np_measure.py`, `snail_bench.py`, KL against production, and optionally a prompt log-probability fetch for BF16 scoring elsewhere;
  - [`n4_pick.py`](runs/n4/n4_pick.py) prints the stage table and the winner by speed score;
  - [`n4_stage12.sh`](runs/n4/n4_stage12.sh) and [`n4_stage34.sh`](runs/n4/n4_stage34.sh) are the four stages, with their rules written in;
  - [`n4_cert.sh`](runs/n4/n4_cert.sh) `FINAL_ENV` makes the winner production. It goes back to the previous config on a failed check, a missed agent bar, or a significant loss on EvalPlus or BFCL against production's run of 12-07.
  - [`n5_kv16.sh`](runs/n4/n5_kv16.sh) and [`n5b_fp16.sh`](runs/n4/n5b_fp16.sh) are the FP16 tests of 12-09: an FP16 cache, then the whole model in FP16, each against production re-measured the same morning.

The test scripts that take production down (`unc_test.sh`, `sm80_test.sh`, `dflash_test.sh`, `dflash_k.sh`, `acc_test.sh`, `stock_acc.sh`, `night_perf.sh`, `ab_seq16.sh`, `normal_switch.sh`, `n4_stage12.sh`, `n4_stage34.sh`, `n4_cert.sh`, `n5_kv16.sh`, `n5b_fp16.sh`) put it back from a `trap` on exit: `active.env` back to `prod.env`, a restart, and the warm-up.
