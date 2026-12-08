# Patches

Four patches. Production runs 04, 02 and 03. Patch 01 is the earlier version of 04, and either one can be selected at start (see [patch sets](#patch-sets-01-or-04-at-start)). [`BUILD.md`](../BUILD.md) has the commands.

| # | File | Changes | Licence | Production |
|---|---|---|---|---|
| 01 | [`01-snailbrainx-sm80.diff`](01-snailbrainx-sm80.diff) | 10 files of the vLLM install: sm80 kernels and DFlash2 hooks | Apache-2.0, snailbrainx | 2026-12-05 10:35 to 2026-12-08 22:22 UTC (patch set `v1`) |
| 04 | [`04-snailbrainx-sm80-v4.diff`](04-snailbrainx-sm80-v4.diff) | 13 files: patch 01's, updated, plus humming MoE tuning for FP8 weights and a lossless low-bit DFlash2 drafter mode | Apache-2.0, snailbrainx | since 2026-12-08 22:22 UTC (patch set `v4`) |
| 02 | [`02-effort-compat.py`](02-effort-compat.py) | the model's `encoding_qwen4.py`: effort names from Qwen3-era clients | Apache-2.0 | 2026-12-05 02:24 UTC, the first production start |
| 03 | [`03-tool-fit-hint.py`](03-tool-fit-hint.py) | the model's `encoding_qwen4.py`: the tool-fit line | Apache-2.0 | 2026-12-06 15:59 UTC |

[`manifest/`](manifest/) has the sha256 of every changed file before and after, and of both patch sets. The vLLM hashes are those of our production install. The encoder hashes are those of the files the two scripts produce; our production copy differs from them only in three comment lines.

## 01: snailbrainx's sm80 kernels

[snailbrainx/qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80) `patches/sm80.diff` at commit `c6db5b56c` (2026-12-04), byte for byte (sha256 `9b96588a…`; git blob `40e1038a`).
- **Target:** it was made for the `vllm/vllm-openai:qwen4` image (vLLM `0.1.dev26393+gf247de72b`).
- **On our nightly** `0.35.0rc1.dev272+g98c7ff973` it applies with `patch -p1` in `site-packages`, with line offsets and one hunk at fuzz 3 (`model.py`, hunk 6). The output is in [`results/r/sm80-patch.txt`](../results/r/sm80-patch.txt).
- **On newer builds:** it does not apply to nightly dev358 (6 hunks fail, [`venv-next-patch-dev358.txt`](../results/r/venv-next-patch-dev358.txt)), because upstream has since changed `hyperconnection.py` and `ops/hc.py` (vllm#71906, #72079).

What it adds:
- **Low-latency GEMMs for sm80** (`low_latency_gemm.py`, `_skinny_gemm.py`).
- **Fused hyper-connection kernels** (`hyperconnection.py`, `ops/hc.py`, `hc_down_silu.py`, `_hc_down_silu_fma.py`) and a fused shared-expert projection.
- **A QSA prefill kernel** for sm80 (`ops/qsa.py`).
- **DFlash2 support for Qwen4** (`model.py`, `qwen3_dflash2.py`, `config.py`). It taps the auxiliary hidden states the drafter reads, and allows the `dflash` method for this model. Upstream vLLM cannot serve a DFlash2 drafter on Qwen4 yet (vllm#56295 and #66787 are open).

**Measured on our build** against the same build without it, both with MTP-2 ([`SUMMARY.md`](../results/logs/SUMMARY.md), `[sm80]`):

| | Without | With 01 | Change |
|---|---:|---:|---:|
| Decode, code, one user | 164.3 | 181.2 | +10% |
| Decode, copy | 208.8 | 231.8 | +11% |
| Decode after a 1K / 128K / 250K prompt | 164 / 154 / 144 | 189 / 181 / 163 | +15% / +17% / +14% |
| 4 / 8 users, total | 294 / 389 | 306 / 429 | +4% / +10% |
| Prefill 4K / 128K / 250K | 6,302 / 6,742 / 6,731 | 7,073 / 7,280 / 7,426 | +12% / +8% / +10% |
| Prefill 16K / 64K | 7,792 / 7,364 | 6,367 / 6,931 | −18% / −6% (restart noise, see below) |
| Top-1 agreement / approx. KL against without | | 96.28% / 0.0090 | inside the noise floor (96.06% / 0.0096) |
| Median power under load | 219 W | 237 W | |

The 16K and 64K dips are most likely restart noise. Prefill swings by ±15–20% between restarts, because the n-gram table is read from disk, and the production round on the same patch later measured 6,217 and 7,063. All gates passed: function, multi-turn, tool stream, agent 40/40, effort and vision.

**Rollback:** unpack the original files you saved before applying it (`sm80-orig.tgz` in BUILD step 3) into `site-packages`. DFlash2 then stops working; switch back to `MTP_N=2` first (`config/variants/prod-mtp.env` was the rollback profile).

## 04: snailbrainx's sm80 patch of 12-08

[snailbrainx/qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80) `patches/sm80.diff` at commit `fe4228b` (2026-12-08, "sm80 v4"), byte for byte (sha256 `565f126e…`; git blob `4191696a`). It replaces patch 01: apply it to the original files, not on top of 01.
- **On our nightly** it applies with `patch -p1 -F3` to the original files plus the two that patch 01 does not touch (`fused_humming_moe.py`, `dflash/utils.py`): 20 hunks with offsets, one at fuzz 3 ([`patch-v4.txt`](../results/r/n4/patch-v4.txt)).
- **What it adds over 01:**
  - **humming MoE configs tuned for FP8 (`float8e4m3`) weights on the CMP's 74 SMs.** They do not apply to INT8 weights, which humming runs on another path;
  - **a new file, `sm80_marlin_v3.py`, for a lossless low-bit drafter mode.** The DFlash2 drafter's lm_head becomes an INT8 hybrid and its MLPs W8A16 Marlin, while the target model stays untouched. It is switched on by environment variables: `QWEN4_DRAFT_LM_HEAD_MARLIN=i8_hybrid`, `QWEN4_DRAFT_MLP_MARLIN=w8`, `QWEN4_TARGET_LM_HEAD_MARLIN=off`, `QWEN4_TARGET_ATTN_W8A16=0`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`.

**Measured in night 4** ([the report](../research/2026-12-08-night-4-report.md)):
- on the INT8 weights with DFlash2 k=3 it is a tie (score 0.998, KL at the noise floor);
- on Qwen's FP8 weights it decodes code 10% faster than INT8 on the same patch.

Production runs it with the MTP head, so its drafter mode is idle there. The environment variables stay in the profile for the DFlash2 profiles.

## Patch sets: 01 or 04 at start

Both patches change the same files, so the vLLM install can carry only one at a time. [`config/patchset.sh`](../config/patchset.sh) keeps each version as a tarball with a sha256 list (`/opt/qwen4/patchsets/v1.tgz` and `v4.tgz`; the lists are [`manifest/patchset-v1.sha256`](manifest/patchset-v1.sha256) and [`manifest/patchset-v4.sha256`](manifest/patchset-v4.sha256)). [`config/start.sh`](../config/start.sh) calls it when the profile sets `PATCHSET`. If the files on disk already match, it does nothing. Otherwise it unpacks the set, removes the stale `.pyc` files and checks every hash again. A profile always starts on the patch it was measured with, at boot too.
- **`v1`** holds patch 01's 10 files plus the two originals patch 04 also changes. Its hashes match [`vllm-after-01.sha256`](manifest/vllm-after-01.sha256).
- **`v4`** holds the 13 files of patch 04.

[`prep_n4.sh`](../bench/runs/n4/prep_n4.sh) builds both from a patch-01 install.

## 02: effort compatibility

Qwen4's encoder accepts `reasoning_effort` `off`, `low`, `high` and `xhigh`, and answers anything else with a 400 error. Qwen3-era clients, and most chat UIs, send `medium` by default. The patch adds eight lines at the top of `normalize_thinking_controls`:
- `medium` becomes `high`;
- `none` and `minimal` become `off`;
- `enable_thinking: false` means `off` whatever effort comes with it.

Run it once on the model folder; it saves the original as `encoding_qwen4.py.orig` and prints the mapping as a self-test. [`bench/effort_check.py`](../bench/effort_check.py) checks all eight thinking settings a client can send.

As the top-level OpenAI field, `reasoning_effort` goes through vLLM's own validation first, which accepts `none`, `minimal`, `low`, `medium`, `high` and `xhigh` and rejects `off`. Inside `chat_template_kwargs` everything above works.

## 03: the tool-fit line

When a request offers tools, the encoder appends one sentence to the first system message, or adds a system message that holds only the sentence:

> If none of the available tools fits the request, answer directly without calling a tool.

Requests without tools are not touched, and list-form system content gets the sentence as an extra text part. Set `TOOL_FIT_HINT = ""` in the encoder to switch it off.

**Why.** The uncensored edit made the model call a tool when none fits much more often: BFCL irrelevance fell from 74% to 55%. Thinking harder does not change that (`off`, `high` and `xhigh` are within noise of each other), but one sentence does. It was tested from the client first, with qeval's `QEVAL_TOOL_SYSTEM` hook, and then in the server:

| BFCL, same 600 items | Without | From the client | **In the server** |
|---|---:|---:|---:|
| Irrelevance (100) | 54% | 76% | **78%** |
| Live irrelevance (150) | 64.7% | 73.3% | **75.3%** |
| All 600 | 73.7% | 80.7% | **81.2%** |

No subset got worse. The certification on production passed: function, multi-turn, tool stream, effort, vision, and agent ×5 at 100/100 with 0 protocol faults ([`toolhint-agent.txt`](../results/r/toolhint-agent.txt), [`cert_toolhint.sh`](../bench/runs/cert_toolhint.sh)).

Both encoder patches keep the file's CRLF line endings, refuse to apply twice, and save the previous version. Applied in order to Beling86's file, they give exactly the hashes in [`manifest/encoder.sha256`](manifest/encoder.sha256).
