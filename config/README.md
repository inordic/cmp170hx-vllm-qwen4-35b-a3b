# Config

| File | Where it goes | What it does |
|---|---|---|
| [`prod.env`](prod.env) | `/etc/qwen4/prod.env` | the production profile. `/etc/qwen4/active.env` is a symlink to it |
| [`start.sh`](start.sh) | `/opt/qwen4/start.sh` | the launcher: turns the profile's variables into `vllm serve` flags |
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
| `MODEL` | the model path | `/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-vision` (stock weights since 12-07; `…-unc-vision`, the uncensored variant, from 12-05 to 12-07) |
| `SERVED`, `HOST`, `PORT` | `--served-model-name`, `--host`, `--port` | `qwen4-35b-a3b`, `0.0.0.0`, 18020 |
| `MAX_LEN`, `GPU_UTIL`, `MAX_SEQS` | `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs` | 1048576, 0.95, 16 (8 until night 3) |
| `LANG_ONLY` | `--language-model-only` when 1 | 0: vision on |
| `KV_DTYPE` | `--kv-cache-dtype` | `fp8` (empty means the model's dtype, BF16) |
| `IDX_DTYPE` | `--attention-config {"indexer_kv_dtype": …}` | `bf16` (FP8 is rejected below sm89) |
| `MOE_BACKEND` | `--kernel-config {"moe_backend": …}` | `humming` (empty means vLLM's choice) |
| `ENGRAM` | `--engram-config` | `{"disk_offload":true}` |
| `SPEC_JSON` | `--speculative-config`, which overrides `MTP_N` | DFlash2, 3 tokens, FA2 with BF16 KV for the drafter |
| `MTP_N` | MTP head with N tokens and `index_share_for_mtp_iteration` | 0 |
| `PREFIX_CACHE` | `--enable-prefix-caching` unless 0 | on |
| `MNBT` | `--max-num-batched-tokens` | 16384 |
| `EXTRA_ARGS` | appended as is | `--enable-chunked-prefill` |

It always adds `--trust-remote-code --dtype bfloat16 --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4`. There is no API key; bind to `127.0.0.1` or put a proxy in front if the network is not trusted.

The unit sets `CUDA_VISIBLE_DEVICES=0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, `LimitMEMLOCK=infinity` and `LimitNOFILE=65536`.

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

The drafter A/B (`ab-*`) and night-3 (`np-*`) profiles are written by their scripts ([`tools/drafter/`](../tools/drafter/), [`bench/runs/night_perf.sh`](../bench/runs/night_perf.sh)) from `prod.env` and are not kept here.
