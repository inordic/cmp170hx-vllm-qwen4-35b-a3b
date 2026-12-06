# qeval: the quality harness

A resumable quality suite for an OpenAI-compatible endpoint, built to compare models and configs on the same items. It is the harness of [cmp170hx-vllm-qwen38-flash-next](https://github.com/inordic/cmp170hx-vllm-qwen38-flash-next/tree/main/qeval), as it ran here: the October version, plus one test hook (`QEVAL_TOOL_SYSTEM`, below). The design notes are in that repository's [`research/quality-eval-design.md`](https://github.com/inordic/cmp170hx-vllm-qwen38-flash-next/blob/main/research/quality-eval-design.md).

## Benchmarks

| Bench | Items | Scored by |
|---|---|---|
| **BFCL v4** | 1,040 items over 11 categories (simple, multiple, parallel, parallel-multiple, irrelevance, the live variants, multi-turn base), plus three extra multi-turn sets (missing function, missing parameter, long context; 30 each) | AST checker and multi-turn state checker, vendored from the gorilla repo in `qeval/bfcl_vendor/` (Apache-2.0; commit in `UPSTREAM_COMMIT`) |
| **EvalPlus** | HumanEval+ 164, MBPP+ 378 | the plus tests, run in a sandbox |
| **LiveCodeBench v6** | 175 problems (easy / medium / hard) | hidden tests, run in a sandbox |
| **Long context** | 180 needles at 32K, 64K and 110K | exact match in code haystacks |

## How it runs

**Sandbox.** Generated code runs as `nobody` in its own network namespace: no network, and no writes outside a temp directory. A self-test runs before every suite and aborts if the isolation is not in place.

```bash
python3 tools/prepare_data.py --dl <downloads> --out data
```

```bash
ENDPOINT=http://127.0.0.1:18020 MODEL=qwen4-35b-a3b TAG=mytag REASONING_EFFORT=high CONCURRENCY=8 LONGCTX_CONCURRENCY=4 ./run_tonight.sh
```

- `prepare_data.py` builds `data/` once from the public releases. Hidden LiveCodeBench tests are decoded with an unpickler that refuses every global.
- `run_tonight.sh` writes results to `results/<tag>/<effort>/<bench>.jsonl`. `PHASES` and `BFCL_SPEC` select benchmarks and categories; `SUITE_MIN` and `B_*` set the time budgets.
- `SHA256SUMS` pins the data files.
- `run_eval.py compare A B … --labels …` makes the paired comparison tables in [`results/quality/`](../results/quality/).

[`bench/runs/quality.sh`](../bench/runs/quality.sh) is how we ran the full suite against production, and [`bench/tooltest.sh`](../bench/tooltest.sh) how we ran the 600-item BFCL tool test.

**Sampling.** The defaults are the model card's: temperature 1.0, top-p 0.95, top-k 20, and here effort `high`, Qwen4's default. Every item gets a fixed seed per (item, repeat), so two runs are paired item by item. `run_eval.py compare` gives paired bootstrap CIs (10,000 resamples) and exact McNemar p-values on the discordant items.

## The tool-line hook

`QEVAL_TOOL_SYSTEM`, if set, is added to the system prompt of every request that offers tools: appended to the first system message, or as a new system message before the others. Requests without tools are not changed. It is how the tool-fit line was tested from the client before it went into the server as [patch 03](../patches/03-tool-fit-hint.py):

```bash
QEVAL_TOOL_SYSTEM="If none of the available tools fits the request, answer directly without calling a tool." ./run_tonight.sh
```

The hook, in `qeval/common.py`, `build_body()`, is the only change to how the harness runs. Besides it, only the usage examples and the defaults (model, port, effort) differ from the October harness.

## Results

[`results/quality/`](../results/quality/) has, per run, the per-item scores (gzipped JSONL without the model's texts), the run's `meta.json` with every setting, and the `summary.json`. The comparison tables are there as `compare_*.md`, `.txt` and `.json`.
