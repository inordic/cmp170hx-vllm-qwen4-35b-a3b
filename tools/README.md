# Tools

## The vLLM venv

[`install-venv.sh`](install-venv.sh) is what built `/opt/qwen4/venv` on 2026-12-04: uv, Python 3.12, and the newest vLLM nightly of that evening (`0.35.0rc1.dev272+g98c7ff973`). [`BUILD.md`](../BUILD.md) step 2 pins that exact build instead.

## Models (`models/`)

| Script | What it does |
|---|---|
| [`download.sh`](models/download.sh) | downloads Beling86's W8A8-INT8 build and Qwen's FP8 release with the hf CLI |
| [`fetch.py`](models/fetch.py), [`dl2.sh`](models/dl2.sh) | list the repo's files from the Hugging Face API, fetch missing or short ones with aria2c, then check every LFS file's sha256 |
| [`msfetch.py`](models/msfetch.py), [`dl_fp8.sh`](models/dl_fp8.sh) | the same from ModelScope, used for the FP8 release when Hugging Face was slow |
| [`make_vision_dir.py`](models/make_vision_dir.py) | `…-W8A8-INT8-vision`: the W8A8 build plus the 333 vision tensors of the FP8 release. Checked against production: config, index and every tensor identical |
| [`build_unc.py`](models/build_unc.py), [`unc_build.sh`](models/unc_build.sh) | the uncensored INT8 build, see below |
| [`build_fp8ple.py`](models/build_fp8ple.py) | `…-W8A8-INT8-fp8ple`: the W8A8 build with the FP8 n-gram table from the FP8 release (round v20; not used) |

### The uncensored INT8 build

[OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) is a BF16 checkpoint, 70 GB, which does not fit on a 64 GB card. Its edit is small, though. In layers 8–33 it removes a rank-2 direction from every weight that writes to the residual stream: attention output, the shared expert, and the down projection of all 256 routed experts. `build_unc.py` moves that edit onto Beling86's INT8 build:

1. **verify:** on an unedited layer (35), checks that OpenUncensored's tensors equal Qwen's originals, then quantizes them with candidate INT8 schemes and compares each with Beling86's INT8 weights. The chosen quantizer is per channel and symmetric, with a small MSE clip search (scale factors 1.0 and 0.98). It reproduces 91% of Beling86's INT8 values exactly, at a slightly lower weight error (0.00820 against 0.00822).
2. **edits:** reads only the edited tensors of OpenUncensored by HTTP range requests. For each, it checks that the change from Qwen's original is rank 2: the relative change is about 0.05, and what remains after removing the rank-2 part is 0.0017, BF16 rounding.
3. **shards:** writes the edited tensors in Beling86's format. Tensors that Beling86 keeps in BF16 stay BF16, and the routed experts are re-quantized to INT8 with that quantizer. The four BF16-expert layers (0, 6, 7, 22) lie outside the edited range. Six of the 20 shards are rewritten (4.8 GB each).

The full log is [`results/logs/unc-build.log`](../results/logs/unc-build.log).
4. **assemble:** `…-W8A8-INT8-unc` links every other file to the W8A8 build, and `…-unc-vision` mirrors the `-vision` folder with links to the rewritten shards.

It runs on the CPU in about 15 minutes. `OU_REV` pins the OpenUncensored revision (default `main`). The results are in the README's [Quality](../README.md#quality) section: refusals from 95/100 to 1/100, EvalPlus +4.8 points, BFCL −2.5 points (all of it irrelevance, fixed by patch 03), and decode unchanged.

## Drafter (`drafter/`)

The DFlash2 self-distillation pipeline from 2026-12-05/06. Its drafter tied with RadixArk's in serving, so it is not in production. The scripts are kept as they ran, with paths under `/root/drafter`.

| Script | Venv | What it does |
|---|---|---|
| [`install-venv.sh`](drafter/install-venv.sh) | | the training venv `/opt/drafter/venv`: torch 2.14.0 cu130, transformers 5.25.1, NeMo AutoModel 0.7.0 without its dependencies |
| [`gen_data.py`](drafter/gen_data.py) | drafter | production answers a prompt mix, keeping the exact token ids it saw and produced (`return_token_ids`); resumable |
| [`split.py`](drafter/split.py) | drafter | holdout split by item, and chunking for export and training |
| [`patch_allow.py`](drafter/patch_allow.py) | | adds `extract_hidden_states` to vLLM's speculative-method allowlist (one line in `config.py`, after patch 01). Revert it after training |
| [`extract.py`](drafter/extract.py) | vLLM | prefills each sample through the serving code path and writes the 5 hidden-state taps the drafter reads; keeps the last 2,056 prompt tokens, because the drafter's window never reaches further back |
| [`dmodel.py`](drafter/dmodel.py), [`model_check.py`](drafter/model_check.py) | drafter | builds the DFlash2 draft model with the target's embedding and `lm_head`, and checks that it loads RadixArk's 81 tensors |
| [`train.py`](drafter/train.py) | drafter | NeMo AutoModel's DFlash2 loss (block CE + candidate-selector CE), fp32 master weights under bf16 autocast, resumable over chunks; keeps a checkpoint only when the holdout improves; output in RadixArk's format |
| [`smoke.sh`](drafter/smoke.sh) | both | the whole pipeline on 60 samples |
| [`night_gen.sh`](drafter/night_gen.sh) | drafter | the data night: about 10K prompts at 24 at a time, with production up and `MAX_SEQS` raised to 32 |
| [`night_train.sh`](drafter/night_train.sh) | both | the training night: holdout, LR pilot, chunks (export → train → delete), then the A/B against RadixArk at k=3, 4 and 5 and the 100-task agent certification |
| [`run_now.sh`](drafter/run_now.sh) | | data night, then training night, in one unit |

**The data mix** ([`gen_data.py`](drafter/gen_data.py)):
- chat from mlabonne's open-perfectblend: UltraChat, LMSYS arena, UltraFeedback, AutoIF;
- code: Evol-CodeAlpaca, UltraInteract;
- maths: MetaMathQA, Orca-Math;
- NousResearch's Hermes function calling (two steps per item) and JSON mode;
- long documents built from source code.

Answers are sampled at temperature 0.6, 0.7 or 1.0, with thinking `high`, `off` or `low`.

**Lessons from running it:**
- **Feature size.** Features take 20.5 KB per token, so a 21M-token pass needs about 430 GB, more than our disk. Export and train in chunks, and size them from the storage that actually fills up: a thin pool's free space is not what the container's `df` shows.
- **Short answers break training.** Answers of 8 tokens or fewer have no valid anchor (`NoValidAnchorsError`), and fewer than 16 anchors crash torch's flex-attention decode kernel. Filter both before training.
- **More passes overfit.** Three passes per chunk at lr 2e-4 overfit: train acceptance rose 4.0 → 4.3 → 4.7 while the holdout fell. One pass at 1e-4, keeping only checkpoints that improve the holdout, gave +3.4% offline.
- **Throughput.** Export runs at 3.3K tok/s and training at 13K tok/s on the CMP 170HX, and both need the GPU alone.
