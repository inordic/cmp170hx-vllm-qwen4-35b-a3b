# Config

| File | Where it goes | What it does |
|---|---|---|
| [`prod.env`](prod.env) | `/etc/qwen4/prod.env` | the production profile. `/etc/qwen4/active.env` is a symlink to it |
| [`start.sh`](start.sh) | `/opt/qwen4/start.sh` | the launcher: puts the profile's sm80 patch set in place, then turns the profile's variables into `vllm serve` flags |
| [`patchset.sh`](patchset.sh) | `/opt/qwen4/patchset.sh` | makes the vLLM install carry patch set `v1` (patch 01) or `v4` (patch 04) from `/opt/qwen4/patchsets/NAME.tgz`, checked by sha256; does nothing if they are already in place ([patches](../patches/README.md#patch-sets-01-or-04-at-start)) |
| [`warmup.py`](warmup.py) | `/opt/qwen4/warmup.py` | sends one request of each shape after every start (standard library only) |
| [`systemd/qwen4-server.service`](systemd/qwen4-server.service) | `/etc/systemd/system/` | the server; reads `active.env`, logs to `/var/log/qwen4-server.log` |
| [`systemd/qwen4-server.service.d/restart.conf`](systemd/qwen4-server.service.d/restart.conf) | `/etc/systemd/system/qwen4-server.service.d/` | restart on failure, 3 tries in 15 minutes |
| [`systemd/qwen4-warmup.service`](systemd/qwen4-warmup.service) | `/etc/systemd/system/` | runs `warmup.py` after every server start (`BindsTo`, `WantedBy` the server) |
| [`systemd/qwen4-prod-at-boot.service`](systemd/qwen4-prod-at-boot.service) | `/etc/systemd/system/` | links `active.env` to `prod.env` before the server starts at boot |
| [`qwen4.logrotate`](qwen4.logrotate) | `/etc/logrotate.d/qwen4` | weekly, 8 kept, `copytruncate` |
| [`moe-configs/`](moe-configs/) | `/opt/qwen4/moe-configs/` | night 3 only: vLLM's `E=256,N=512,device_name=NVIDIA_A100_80GB_PCIe.json` under our device name, read when `VLLM_TUNED_CONFIG_FOLDER` points here |
| [`variants/`](variants/) | `/etc/qwen4/` | every profile tested, one per round |

## How a profile becomes a server

`start.sh` reads only environment variables:

| Variable | Flag | Production |
|---|---|---|
| `PATCHSET` | runs `patchset.sh NAME` before the server starts | `v4` (since 12-08; none, which meant patch 01, before) |
| `MODEL` | the model path | `/opt/qwen4/models/Qwen4-35B-A3B-FP8-prod-mtp1207` since 12-08: Qwen's FP8 checkpoint with the MTP update of 12-07 and our encoder. Before: `…-W8A8-INT8-vision` (stock, 12-07 to 12-08) and `…-unc-vision` (uncensored, 12-05 to 12-07) |
| `SERVED`, `HOST`, `PORT` | `--served-model-name`, `--host`, `--port` | `qwen4-35b-a3b`, `0.0.0.0`, 18020 |
| `MAX_LEN`, `GPU_UTIL`, `MAX_SEQS` | `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs` | 524288 (1048576 until 12-08), 0.95, 16 (8 until night 3) |
| `LANG_ONLY` | `--language-model-only` when 1 | 0: vision on |
| `KV_DTYPE` | `--kv-cache-dtype` | empty, which means the model's dtype, BF16 (`fp8` until 12-08) |
| `IDX_DTYPE` | `--attention-config {"indexer_kv_dtype": …}` | `bf16` (FP8 is rejected below sm89) |
| `MOE_BACKEND` | `--kernel-config {"moe_backend": …}` | `humming` (empty means vLLM's choice) |
| `ENGRAM` | `--engram-config` | `{"disk_offload":false}`: the FP8 table in host RAM (`true`, read from disk, until 12-08) |
| `SPEC_JSON` | `--speculative-config`, which overrides `MTP_N` | not set (until 12-08: DFlash2, 3 tokens, FA2 with BF16 KV for the drafter) |
| `MTP_N` | MTP head with N tokens and `index_share_for_mtp_iteration` | 3 (0 from 12-05 to 12-08) |
| `QWEN4_DRAFT_LM_HEAD_MARLIN`, `QWEN4_DRAFT_MLP_MARLIN`, `QWEN4_TARGET_LM_HEAD_MARLIN`, `QWEN4_TARGET_ATTN_W8A16`, `VLLM_MARLIN_USE_ATOMIC_ADD` | read by patch 04 itself | `i8_hybrid`, `w8`, `off`, `0`, `1`: the lossless drafter mode, used only by DFlash2 profiles |
| `PREFIX_CACHE` | `--enable-prefix-caching` unless 0 | on |
| `MNBT` | `--max-num-batched-tokens` | 16384 |
| `EXTRA_ARGS` | appended as is | `--enable-chunked-prefill` |

It always adds `--trust-remote-code --dtype bfloat16 --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4`. There is no API key; bind to `127.0.0.1` or put a proxy in front if the network is not trusted.

The unit sets `CUDA_VISIBLE_DEVICES=0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, `LimitMEMLOCK=infinity` and `LimitNOFILE=65536`.

The unit passes every line of `active.env` to `start.sh` as an environment variable, so the patch's own variables need no flag.

**Changing a setting:** edit `prod.env`, then `systemctl restart qwen4-server`. The warm-up follows by itself. **Testing a profile:** link `active.env` to it and restart, as [`bench/runs/round.sh`](../bench/runs/round.sh) does. A reboot always comes back on `prod.env`.

## The variants

Profiles of the test rounds, all on `127.0.0.1`. Results for each are in [`results/r/`](../results/r/) under the same name, and in the run log [`results/logs/SUMMARY.md`](../results/logs/SUMMARY.md).

| Files | What they test |
|---|---|
| `v1-card` … `v20-fp8ple` | night 1, one change per round. They start from Beling86's card recommendation (`v1`: humming, 2K batch, MTP 3, FP8 KV, 262K) and end at the 1M-context profile with vision (`v18`), Qwen's FP8 checkpoint (`v19`) and the FP8 n-gram table (`v20`). [`results/logs/rounds.log`](../results/logs/rounds.log) has every round |
| `final` | the first production profile, 2026-12-05 02:24 UTC: v18 with the served name |
| `q-fp8` | Qwen's FP8 checkpoint, served for one EvalPlus run (02:55–03:19 UTC, 12-05) |
| `prod-stock` | rollback profile: stock W8A8 weights, MTP-2 |
| `unc` | uncensored weights, MTP-2 (the 12-05 morning A/B) |
| `sm80`, `prod-mtp` | uncensored + patch 01, MTP-2; `prod-mtp` was the rollback profile after DFlash2 went in |
| `dflash`, `dflash-k4`, `dflash-k3` | DFlash2 with 7, 4 and 3 draft tokens |
| `prod-k3`, `acc-base` | the production DFlash2 k=3 profile (the same as `prod.env` before the tool line, which lives in the model folder) |
| `acc-prob`, `acc-block`, `acc-tap` | acceptance options: probabilistic drafts, block verification, and the drafter reading the mean of the 4 residual streams (`QWEN4_DFLASH_TAP=streams_mean`) |
| `stock-k3`, `stock-k3-base` | DFlash2 k=3 on the stock weights, to see whether the uncensored edit costs acceptance |
| `prod-1207` | production from 12-07 to 12-08: stock W8A8, patch 01, DFlash2 k=3, FP8 KV, 1M, table on disk. The rollback profile (add `PATCHSET=v1`) |
| `n4-base` | the same with `PATCHSET=v1`: night 4's baseline |
| `n4-v4k3`, `n4-v4k5`, `n4-v4k7` | night 4 stage 1: patch 04 on the W8A8 weights, DFlash2 3 / 5 / 7 tokens |
| `n4-fp8-disk`, `n4-fp8-ram`, `n4-w8fp8t-ram` | stage 2: Qwen's FP8 weights with the table on disk and in RAM, and W8A8 with Qwen's FP8 table in RAM. **`n4-fp8-ram` is the 1M profile** |
| `n4-bf16kv` | stage 3: `n4-fp8-ram` with BF16 KV at 512K |
| `n4-mtp2`, `n4-mtp3`, `n4-mtp4` | stage 4: `n4-bf16kv` with Qwen's updated MTP head instead of DFlash2. **`n4-mtp3` is production** |

The drafter A/B (`ab-*`) and night-3 (`np-*`) profiles are written by their scripts ([`tools/drafter/`](../tools/drafter/), [`bench/runs/night_perf.sh`](../bench/runs/night_perf.sh)) from `prod.env` and are not kept here.
