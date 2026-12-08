# Notice

This repository (scripts, configs, documents, the quality harness) is MIT-licensed; see [`LICENSE`](LICENSE). It builds on, and runs, the following work under their own terms. No model weights, drafter weights, datasets or firmware are included.

## Engine

- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm)), Apache-2.0, nightly `0.35.0rc1.dev272+g98c7ff973` (commit `98c7ff97397406a21b59494d9ce7aa4f63fff264`), with its dependencies, among them humming-kernels 0.1.20, flashinfer-python 0.7.6.post1 and torch 2.14.0. Not redistributed.

## Patches

- **01** is `patches/sm80.diff` from snailbrainx, [qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80), commit `c6db5b56c`, Apache-2.0, included unchanged. Its licence is in [`patches/01-snailbrainx-sm80.LICENSE`](patches/01-snailbrainx-sm80.LICENSE). It modifies vLLM source (Apache-2.0).
- **04** is the same file at commit `fe4228b` (2026-12-08), Apache-2.0, included unchanged. The licence file at that commit is identical to the one above. It also modifies vLLM source (Apache-2.0).
- **02 and 03** are ours. They modify `encoding_qwen4.py`, the chat encoder shipped with Qwen4-35B-A3B (Apache-2.0), contain short excerpts of it as anchors, and are provided under Apache-2.0.

## Models

None are included; the scripts download them.
- **Qwen4-35B-A3B** and **Qwen4-35B-A3B-FP8** by the Qwen team, Apache-2.0. We use the FP8 release's vision tower.
- **Beling86/Qwen4-35B-A3B-W8A8-INT8**, Apache-2.0: the INT8 weights we serve.
- **OpenUncensored/Qwen4-35B-A3B-Uncensored**, Apache-2.0: `tools/models/build_unc.py` reads its edited tensors and writes them into the INT8 build on your machine.
- **RadixArk/Qwen4-35B-A3B-Dflash2**: the drafter in production. Its card states no licence, so we do not redistribute it or the drafter we fine-tuned from it.

## Tools

- `tools/drafter/` uses **NVIDIA NeMo AutoModel** 0.7.0 (Apache-2.0) for the DFlash2 model and loss, installed separately.
- The drafter data mix is downloaded by the scripts and not included. It draws on mlabonne's open-perfectblend (UltraChat, LMSYS arena, UltraFeedback, AutoIF), Evol-CodeAlpaca, UltraInteract, MetaMathQA, Orca-Math and NousResearch's Hermes function-calling sets, each under its own licence.
- The bench scripts `perf_exact.py`, `decode_code.py`, `copy_decode.py`, `conc_stagger.py`, `func_check.py`, `multiturn_check.py` and `tool_stream_check.py` are ours.

## Benchmarks

- **BFCL v4** (gorilla project, Apache-2.0): checker code vendored in `qeval/qeval/bfcl_vendor/` with its licence.
- **EvalPlus** (HumanEval+, MBPP+) and **LiveCodeBench**: their data is fetched by `qeval/tools/prepare_data.py` and is not included.
- **JailbreakBench**: `bench/refusal_check.py` reads its 100 harmful behaviours from a local CSV, which is not included. The stored results hold counts and lengths only.

## References

- **PixelML**'s `club-170hx` notebook (2026-12-04), the akumaburn and Tech2wild model cards, and the vLLM and SGLang PRs and issues cited in [`research/`](research/) are referenced, not included.

Not affiliated with NVIDIA, the Qwen team, Beling86, OpenUncensored, RadixArk, PixelML, snailbrainx or the vLLM project.
