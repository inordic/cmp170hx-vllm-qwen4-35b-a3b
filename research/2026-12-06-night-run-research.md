# Night-run research, 2026-12-06 (web only)

Context: Qwen4-35B-A3B on 1x CMP 170HX (SM80, 64 GB), vLLM nightly
`0.35.0rc1.dev272+g98c7ff973` + snailbrainx/qwen4-35b-sm80 patch, Beling86 W8A8-INT8
(humming MoE as W8A16), DFlash2 k=3, `--engram-config '{"disk_offload":true}'`.

Source types: "PR" and "issue" mean GitHub pull requests or issues, not release notes.
"Model card" means a community Hugging Face card. Nothing here was measured by us.

---

## 1. vLLM release state

### 0.35.0 stable: not released (checked 2026-12-06)
- Latest stable is **v0.34.0, 2026-11-16** (GitHub "Latest"; PyPI shows the same).
  https://github.com/vllm-project/vllm/releases , https://pypi.org/project/vllm/#history
- Tags: v0.35.0rc0 (2026-12-01, 6b013f5), **v0.35.0rc1 (2026-12-04, 76491c6)**, v0.34.1rc0 (2026-11-24).
  https://github.com/vllm-project/vllm/tags
- rc1 = rc0 + 12 cherry-picks (Transformers backend, KV offload, CI, flashinfer-python 0.7.6.post1 bump
  for SM90 AOT MoE). It **does not contain** "[Model] Add Qwen4 MoE" (#71659) or 98c7ff9.
  https://github.com/vllm-project/vllm/compare/v0.35.0rc0...v0.35.0rc1
  - Inference (not stated anywhere): 0.35.0 final, if cut from that release branch, would not
    recognise `qwen4_moe` unless #71659 is cherry-picked. Keep using main nightlies or the `:qwen4` image.
  - The rc1 notes say nothing about Qwen4, SM80/Ampere, engram/PLE disk_offload, DFlash2 or humming.
- No v0.35.0 release-tracker issue found, so there is no published date.

### Where our build sits
- 98c7ff9 = "[Bugfix] Ship vllm/utils/numa_wrapper.sh in the wheel" (#65756), merged 2026-12-04 on main.
  https://github.com/vllm-project/vllm/pull/65756
- It is 5 commits after **937ab38 "[Model] Add Qwen4 MoE" (#71659, 2026-12-04)**, so our build already has
  upstream Qwen4 MoE support. (A model card reports `0.35.0rc1.dev267+g937ab3837` for the #71659 merge,
  which fits dev272 = 5 commits later.)
  https://github.com/vllm-project/vllm/commits/main/?since=2026-12-03&until=2026-12-04
- Also already in our build: c1c0489 "[Qwen4Exp] Reject the FP8 QSA indexer cache below SM89" (#71748),
  so keep `indexer_kv_dtype` bf16 on SM80.

### Merged on main after 98c7ff9 that touch Qwen4 or Ampere (Dec 4-6)
| Commit | PR | What | Matters for SM80? |
|---|---|---|---|
| 943e6dd | #71906 (Dec 5) | Use the Triton HC up+gate-mix kernel on SM8x from 32 tokens | Yes. Tested on RTX 3080 (SM86) only: kernel 1.22x at M=32 up to 1.6x at M=8192, e2e +2% at c=64, no change at c=1/16. Touches `qwen4_exp/nvidia/hyperconnection.py`, a file the snailbrainx patch replaces. https://github.com/vllm-project/vllm/pull/71906 |
| f279912 | #72079 (Dec 5) | hc_combine_norm: one tile per stream, scalar injection | Arch-generic Triton. Benchmarked on GB200/H200 only: single-stream TPOT -2.5% on Qwen4-35B-A3B. Touches `ops/hc.py`, also a snailbrainx-patched file. https://github.com/vllm-project/vllm/pull/72079 |
| e634a0d | #71166 (Dec 6) | GDN ReplaySSM: rings stored in the SSM-state dtype (fp32 state gives fp32 rings) | Accuracy fix behind `--use-replayssm` / `--mamba-ssm-cache-dtype`. Benchmarked on Qwen3.5/3.8, Qwen4 not named. https://github.com/vllm-project/vllm/pull/71166 |
| 1bd0ced | #71852 | `--max-model-len auto` works when the config has no length key | Minor |
| others | #71783, #71869, #71876, #72087, #72187 | SM100/SM120/SM90 kernels; ROCm/XPU Qwen4 work | No |
Commit lists: https://github.com/vllm-project/vllm/commits/main/?since=2026-12-04&until=2026-12-07

### Open PRs to watch (none merged as of 2026-12-06)
- **#66464 "[Engram] PLE disk_offload: batched O_DIRECT reader (io_uring with pread fallback)"**: this is the
  "batch the per-row preadv reader" work. It replaces per-row buffered `os.preadv` with merged block-aligned
  extents (up to 64 KiB) read with O_DIRECT (io_uring, then pread, then buffered). New EngramConfig fields:
  `disk_offload_reader` (auto|io_uring|pread|buffered), `disk_offload_threads` (16), `disk_offload_queue_depth` (16).
  The author reports on GB300: TTFT 1.65-2.15x lower than the buffered reader, page cache use 47.5 GiB to 0. At c=1,
  decode is 2-5% slower than main when the page cache is warm. Status: open, needs a rebase, maintainer CI not yet run.
  A reviewer (Dec 4) says Docker's default seccomp blocks io_uring, which forces the slower pread path.
  Stacked follow-up **#66941** reads the next prefill chunk's rows during the current step.
  https://github.com/vllm-project/vllm/pull/66464 , https://github.com/vllm-project/vllm/pull/66941
  - Others: #67347 shares the disk_offload checkpoint row reader; #69479 adds ROCm PLE disk offload.
  - Merged earlier and already in our build: #59958 "[Qwen4Exp] PLE disk offload" (Oct 30), #62847 (Nov 25)
    stages CPU-offloaded PLE rows on the host when UVA is unavailable.
- **#72080** Split-K Triton HC down+SiLU for SM8x decode. Kernel 1.68-2.80x at M=1..64 on the 2048/256 shape on SM86.
  A reviewer timed the kernel on a **CMP 170HX**: faster on 2048/256 (our shape), about 11% slower on 2560/320
  at M=48/64. E2E on 2x3080: +1-4%, later within noise. Status: changes requested.
  https://github.com/vllm-project/vllm/pull/72080
- #72207 FP8 QSA split-K tuning on SM86; #64636 SM80 TP=8 skinny GEMM plans; #69177 W8A16 for the FP8 draft
  lm_head on GPUs without FP8 GEMMs; #67745 prefer Humming over Marlin for block-FP8 on SM86.
- **DFlash2 for Qwen4 upstream:** #56295 "qwen4_exp cannot serve DFlash/DSpark drafters" and #66787 (capture
  Qwen4Exp aux states for PP spec decode) are both **open**. Upstream Qwen4 + DFlash2 therefore still depends on
  the snailbrainx patch, which edits `model.py` and `config.py` for DFlash2. #72096 (open) stops an NVFP4 KV dtype
  leaking into DFlash drafters.
- #72035 (open): SM86 (2x RTX 3090) numbers for the Qwen4-35B-A3B recipe on v0.34.0 + community patch,
  `--engram-config '{"disk_offload":true}'`, c=1 145-164 tok/s, c=8 548-621 tok/s aggregate.
  https://github.com/vllm-project/vllm/pull/72035

### vLLM's own Qwen4 material (2026-12-04 blog)
- Day-0 support covers Blackwell, Hopper, MI350X/355X and Zhenwu PPU. NVFP4 sparse attention runs on SM89/90/10x/12x.
  **SM80 is not listed.** The image is `vllm/vllm-openai:qwen4`. Only MTP is covered (3 tokens): no
  `--engram-config`/disk_offload, no DFlash2, no humming, no INT8.
  https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b

### snailbrainx/qwen4-35b-sm80
- 4 commits, all dated 2026-12-04. No issues, no PRs, no upstream PR linked, and no HF page
  (https://huggingface.co/snailbrainx returns 404).
  https://github.com/snailbrainx/qwen4-35b-sm80
- Built against the `vllm/vllm-openai:qwen4` image of 2026-12-03 (`0.1.dev26393+gf247de72b`), pinned by digest.
  README: "Expect to redo the patches when that image or upstream vLLM changes these files." There are no notes for
  newer builds.
- Patched files: low_latency_gemm.py, _skinny_gemm.py, qwen3_dflash2.py, hyperconnection.py, hc.py,
  hc_down_silu.py, _hc_down_silu_fma.py, model.py, qsa.py, config.py.
  - **hyperconnection.py and hc.py changed upstream after 98c7ff9** (#71906, #72079), so expect conflicts if we
    move to a newer nightly.
- Tested on a CMP 170HX at 180 W with the W4A16 + FP8-PLE checkpoint (Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE).
  **Its DFlash2 default "guesses 7 tokens a step"** (we run 3). SGLang's recipe also uses block_size 8 (7 drafts).
  `TABLE=disk` is marked untested. Its numbers (tok/s, 1 user, DFlash2): lists 646, code 518, prose 290, random 172.
- Upstream status: not merged. Related upstream SM8x work (#71906 merged, #72080 open) is by other authors.

---

## 2. SGLang for Qwen4-35B-A3B

**Verdict: not a viable overnight swap for our INT8 checkpoint.** Hard blocker: SGLang raises
NotImplementedError for compressed-tensors W8A8-INT8 MoE on CUDA.

- **Support status:** Day-0 Qwen4 support is **PR #55182, still open** (opened 2026-12-04, base CI failed).
  https://github.com/sgl-project/sglang/pull/55182
  - Not in **SGLang v1.0.0 (2026-12-04)** or PyPI. A community issue says v1.0.0 has `qwen4_exp` but not the
    `qwen4_moe` alias, the qwen4 parsers or the QSA fixes.
  - Ways to run it: Docker `lmsysorg/sglang:qwen4` (updated 2026-12-04, about 15.5 GB amd64), or build from
    `refs/pull/55182/head` with `pip install -e python`.
  https://github.com/sgl-project/sglang/releases , https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
- **SM80:** Not in the cookbook hardware list (H200/B200/B300/GB300, MI350X/355X, PPU, GB10, RTX PRO 6000, 5090).
  - `--qsa-indexer-dtype fp8_e4m3` needs SM90/SM100/SM12x.
  - Open SGLang PRs for pre-SM89 GPUs: #48759 "decode the fp8 PLE table on SM80", #55622 "read an FP8 KV pool
    as bytes on GPUs before SM89", #54686 "route SM86/SM89 QSA to Triton packed decode", #55617 "FA4 ... sm80
    varlen path", #38859 "FP8 E4M3 inference on SM80".
  - Community bring-up on SM86 (2x3090, **GitHub issue, not official**): it needed the PR 55182 tree plus local
    patches. Those patches cover the FP8 PLE gather, QSA decode moved off FA4 CuTe to Triton, and split-K sparse decode.
    The official FP8 checkpoint was excluded because there is "no Ampere FP8 MoE path". Plain decode ran 128-135
    tok/s, MTP 241 tok/s at 1K, DFlash2 212 tok/s at 2K, about 150-180 tok/s at 131K-258K
    (W4A16 compressed-tensors, TP2).
    https://github.com/mattbucci/2x-3090-GA102-300-A1-sglang-inference/issues/45
  - **No A100/SM80 numbers for this model on SGLang found.** FA3 is only used in the PPU recipe; NVIDIA uses
    FlashInfer for GDN.
- **PLE / engram offload: supported.**
  - `--ple-offload-embedding` (host, `--ple-offload-backend pinned` is the default).
  - `--ple-offload-backend file` reads from disk with an 8 GiB resident-set cap.
  - `--no-ple-offload-embedding` keeps the table on the GPU.
  - Cookbook sizes: about 38 GiB BF16, about 19 GiB FP8/NVFP4. A 5090 run used about 25 GiB pinned host RAM.
- **INT8 W8A8: blocked.** In `compressed_tensors.py` the dynamic-token W8A8 MoE branch returns NPU or SAIL
  schemes, otherwise raises "The W8A8Int8 Fused MoE scheme is implemented only for NPU and SAIL for now."
  https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py
  - The akumaburn W8A8 model card says the same.
  - Forcing `--quantization w8a8_int8` ignores the HF quant config, so the Beling86 ignore list (BF16 attention,
    shared experts, MoE layers 0/6/7/22) would not be honoured. Untested, and probably fails to load.
  - Workable SGLang formats on Ampere: W4A16 (compressed-tensors wNa16, used in the 3090 issue) or NVFP4 via the
    Marlin fallback (the SGLang quantization docs list Marlin for NVFP4 on SM80-SM90).
- **DFlash2 with RadixArk's drafter: supported in SGLang (it is the drafter's only listed engine).**
  - Card: build `radixark/sglang-day0-qwen4` at e5465283, tested TP1 on GB300 with the NVFP4 target.
  - Flags: `--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16
    --speculative-use-block-verification`.
  - Pooled acceptance length 4.35 (T=1) / 4.66 (greedy) at a 40,960-token context. No SM80 data. No licence stated.
  https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
  - The SM86 community run confirmed DFlash2 works but was slower than MTP there.
- **Install requirements:**
  - v1.0.0 pyproject pins torch==2.14.1, flashinfer_python[cu13]==0.7.4, sglang-kernel==0.4.11,
    transformers==5.19.0, Python >=3.11, cu13 extras (including humming-kernels).
  - Release notes: the PyPI package needs a CUDA 13 driver **and a CUDA toolkit >= 13.0 on the system**, which
    conflicts with our no-nvcc container. The Docker images need only the driver. The CUDA 12 lane is retired.
  https://raw.githubusercontent.com/sgl-project/sglang/v1.0.0/python/pyproject.toml

---

## 3. vLLM fused-MoE Triton tuning (`benchmarks/kernels/benchmark_moe.py --tune`)

### Shape (Beling86 config.json, text_config)
- num_experts 256, num_experts_per_tok 8, moe_intermediate_size 512, shared_expert_intermediate_size 512,
  hidden_size 2048, 40 layers (pattern: 3 linear_attention + 1 full_attention).
- Experts are INT8 in 36 layers. **Layers 0, 6, 7 and 22 keep BF16 experts.**
  https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8
- The script supports this architecture: `Qwen4MoeForConditionalGeneration` reads `text_config.num_experts`,
  `num_experts_per_tok`, `moe_intermediate_size`, `hidden_size`.
  https://raw.githubusercontent.com/vllm-project/vllm/main/benchmarks/kernels/benchmark_moe.py

### Command
```
pip install ray   # the script uses Ray, one worker per visible GPU
python benchmarks/kernels/benchmark_moe.py --model <local Beling86 dir> \
    --tp-size 1 --dtype auto --tune --trust-remote-code --save-dir ./moe_tuned \
    [--batch-size 1 2 4 8 16 24 32 48 64 96 128 256 512 1024 2048 4096]
```
- `--tp-size` **defaults to 2**. Without `--tp-size 1` the file would be N=256.
- `--dtype` choices are only auto | fp8_w8a8 | int8_w8a16 | int4_w4a16. **There is no int8_w8a8 tuning mode.**
- Default batch sizes: 1 2 4 8 16 24 32 48 64 96 128 256 512 1024 1536 2048 3072 4096.
- Search space (CUDA): BLOCK_M {16,32,64,128,256} x BLOCK_N {32,64,128,256} x BLOCK_K {64,128,256} x GROUP_M {1,16,32,64}
  x warps {4,8} x stages {2,3,4,5} = 1920 configs per batch size, 20 iterations each.
- The script prints "Tuning took X seconds".

### File name and lookup
- `get_config_file_name` builds `E={E},N={N},device_name={dev}{,dtype=X}{,block_shape=[..]}.json`.
  N = shard_intermediate_size // 2 = 512 at TP1.
- `_get_config_dtype_str` returns fp8_w8a8 / fp8_w8a16 / int8_w8a16 / int4_w4a16 / float32, else **None**.
  So **BF16 and Triton int8_w8a8 both use the no-dtype file**:
  `E=256,N=512,device_name=<dev>.json`. `--dtype int8_w8a16` writes `...,dtype=int8_w8a16.json`.
  https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/config.py
- Lookup order: `$VLLM_TUNED_CONFIG_FOLDER` first, then `vllm/model_executor/layers/fused_moe/configs/`.
  - When a file loads, vLLM logs "Using configuration from %s for MoE layer."
  - Otherwise it warns "Using default MoE config. Performance might be sub-optimal! Config file not found at %s".
    **That warning prints the exact file name vLLM expects, which is the easiest way to get the device-name string.**
  - Lookup is disabled when VLLM_BATCH_INVARIANT is set.
  https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/fused_moe.py
- Device name: `get_device_name_as_file_name()` takes `current_platform.get_device_name()`
  (NVML `nvmlDeviceGetName`, or `torch.cuda.get_device_name` without NVML) and applies `re.sub(r"[\s/]+","_",name)`.
  No other normalisation (only H200-family names are special-cased).
  - "NVIDIA CMP 170HX" would become **`NVIDIA_CMP_170HX`**, assuming NVML returns that exact string.
    Not verified on the box: check the warning line or run `get_device_name_as_file_name()`.
  https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/utils/platform_utils.py
- Already upstream: **`E=256,N=512,device_name=NVIDIA_A100_80GB_PCIe.json`** (BF16, PR #55511, merged 2026-09-06).
  - It was tuned for Qwen3.5-122B-A10B at TP2 (same E/N, different hidden size).
  - Free baseline: copy it as `E=256,N=512,device_name=NVIDIA_CMP_170HX.json` into VLLM_TUNED_CONFIG_FOLDER.
  - No E=256,N=512 file exists for any A100 int8 variant.
  - Some upstream files carry `dtype=int8_w8a8` in the name (e.g. `E=256,N=128,...A100-SXM4-80GB,dtype=int8_w8a8.json`).
    Current `_get_config_dtype_str` never produces that suffix, so those files look orphaned (inference).

### Runtime and gains reported on Ampere
- **PR #55511** (BF16, E=256,N=512, A100 80GB PCIe): `--tp-size 2 --dtype auto --tune` over the full default
  batch list took **10,292 s (about 2 h 51 min) on 8x A100 PCIe**.
  - Batch sizes are spread round-robin over the GPUs, so one GPU would take several times longer.
  - Rough bound (our arithmetic): up to about 23 GPU-hours for the full list. Restrict `--batch-size` for an overnight run.
  - Kernel gains: -7.9% at M=1, -2.5 to -3.1% at M=4..64, -8.6% at 256, -19.4% at 1024, -17.6% at 4096.
    No e2e numbers.
  https://github.com/vllm-project/vllm/pull/55511
- **PR #69721** (open, Qwen3-30B-A3B BF16, A100 80GB PCIe): kernel -11.6 to -15.3% at 513-2048 tokens (TP1).
  E2E at TP2 c=1: +1.9 to +2.2% output tok/s, TPOT -2.1%.
  - An external commenter found an independent TP1 tune 1.14x better at 4096 tokens, 1.05x at 256.
  - Tuning time not reported.
  https://github.com/vllm-project/vllm/pull/69721
  - The PR page also has a bot notice addressed to AI agents (asking them to close low-benefit PRs). It was ignored.
- Takeaway: small decode gains (a few %), larger prefill gains (10-20% kernel time). E2E effect at c=1 is around 2%.

### Does humming use these Triton configs? No evidence that it does.
- Humming is its own JIT kernel library (NVRTC with NVCC fallback; `HUMMING_COMPILER=nvrtc|nvcc` per a third-party
  wiki). It picks tuning configs by "device-specific heuristics". Autotune is announced as future work.
  - TuningConfig fields: block_shape, warp_shape, num_stages, use_stream_k, ... set at invocation time.
  - No documented file or env var for custom configs, and no tuning script.
  https://vllm.ai/blog/2026-10-21-humming , https://github.com/vllm-project/humming/blob/main/docs/config.md
- vLLM KernelConfig documents `moe_backend` triton | marlin | humming | batched_triton | triton_unfused.
  It has no humming tuning fields. The only autotune switches are FlashInfer and ROCm ones.
  https://docs.vllm.ai/en/latest/api/vllm/config/kernel/
- Implication (inference; confirm from the startup log):
  - With `moe_backend: humming`, the 36 INT8 expert layers ignore Triton tuning.
  - The **4 BF16 expert layers (0, 6, 7, 22) probably run the unquantized Triton fused-MoE path**, which reads
    `E=256,N=512,device_name=NVIDIA_CMP_170HX.json`. Tuning with `--dtype auto` targets exactly those layers.
  - It would also cover `moe_backend: triton` (true W8A8), but those tiles would be tuned for BF16, because the
    script cannot tune int8_w8a8.
  - If the startup log shows no "Using default MoE config" warning, Triton MoE is not in play and the tuning run
    can be skipped.

---

## Reference numbers from the same GPU (community model cards, CMP 170HX, vLLM)
- Beling86 W8A8 (card): humming about 216.9 tok/s, Triton about 207.5 tok/s aggregate at 3-way batch, no MTP.
  38.57 GiB weights, about 295k FP8 KV tokens at 0.88 utilisation.
- akumaburn SmoothQuant W8A8 (card, vLLM 0.35.0rc1.dev267+g937ab3837):
  - MTP x2: 1 user 260/243/214 tok/s, 16 users 2428/1727/1573 tok/s.
  - Without MTP (sm80 patch): about 145 tok/s.
  - Prefill about 7k tok/s on random tokens.
  https://huggingface.co/akumaburn/Qwen4-35B-A3B-LiberShift-SmoothQuant-W8A8-INT8
- snailbrainx (W4A16 + FP8 PLE, DFlash2 with 7 drafts): 1 user 646/518/290/172 tok/s, 32 users 4293/2928/1821/892 tok/s.
