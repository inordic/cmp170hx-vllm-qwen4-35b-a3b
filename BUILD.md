# Build: from one CMP 170HX to a running server

This is the route we took. **Since 2026-12-08 production runs Qwen's FP8 checkpoint with patch 04, the FP8 n-gram table in RAM, BF16 KV and the MTP head (steps 3b and 4.5).** The W8A8 steps stay, because the rollback profile and the 1M variants use them. The paths are ours: `/opt/qwen4` for the venv, launcher and models, `/etc/qwen4` for the profiles, and `/root/tune` for the test scripts. Adjust them to your system. Each step says how to check it before you go on.

## 0. Hardware and host

| Item | Ours | Notes |
|---|---|---|
| Card | 1× CMP 170HX | unlocked to 64 GiB with the CMP unlocker driver (open driver 610.57.04 + DKMS). VBIOS 92.00.6D.00.0A (300 W), power limit 300 W. A 250 W card works too, a little slower |
| Slot | PCIe Gen2 ×16 | one card, no P2P needed |
| Host | AMD Threadripper 2970WX, 94 GB RAM, Proxmox VE (kernel 7.0.14-pve) | the container gets 12 cores and 48 GB |
| Disk | NVMe, ~200 GB used | 57 GB for Qwen's FP8 release (production since 12-08) plus 3 updated shards, 79 GB for the W8A8 checkpoint, 29 GB for the uncensored shards, 0.8 GB for the drafter. With the table on disk it is read from these files during serving, so they have to be on fast storage |

**Check:** `nvidia-smi --query-gpu=name,vbios_version,power.limit,memory.total --format=csv` shows the CMP 170HX with 65536 MiB.

If the container's disk is a thin LVM volume, its `df` does not show the pool's free space. Check the pool on the host (`lvs`) before large writes.

## 1. Container

An unprivileged LXC with the GPU passed through as device nodes and the host's `libcuda` and `libnvidia-ml` bind-mounted, like [the Qwen3.8-Flash-Next build's](https://github.com/inordic/cmp170hx-vllm-qwen38-flash-next/blob/main/config/host/lxc-container.conf) but with one card. Ubuntu 24.04, Python 3.12. The server unit sets `LimitMEMLOCK=infinity`, which the pinned n-gram mode tested in night 3 needs; give the container `lxc.prlimit.memlock: unlimited` too.

There is no `nvcc` in our container. Everything below works without it, which is why the drafter is forced onto FA2 (step 5).

**Check:** `nvidia-smi` inside the container lists the card with 64 GiB.

## 2. vLLM

The build is the vLLM nightly `0.35.0rc1.dev272+g98c7ff973` from 2026-12-04, five commits after upstream added Qwen4 MoE (#71659). It brings torch 2.14.0 (CUDA 13.0), triton 3.8.0, flashinfer-python 0.7.6.post1 and humming-kernels 0.1.20.

```bash
python3 -m venv /opt/qwen4/tools && /opt/qwen4/tools/bin/pip install -q uv "huggingface_hub[cli]"
/opt/qwen4/tools/bin/uv venv -p 3.12 /opt/qwen4/venv && . /opt/qwen4/venv/bin/activate
/opt/qwen4/tools/bin/uv pip install "vllm==0.35.0rc1.dev272+g98c7ff973" --pre \
    --extra-index-url https://wheels.vllm.ai/98c7ff97397406a21b59494d9ce7aa4f63fff264 --index-strategy unsafe-best-match
```

[`tools/install-venv.sh`](tools/install-venv.sh) is what we ran on 2026-12-04: it installed the newest nightly of that evening, which was this build. The command above pins it through vLLM's per-commit wheel index (commit `98c7ff97397406a21b59494d9ce7aa4f63fff264`). A newer nightly will not take patch 01 cleanly: dev358 rejects 6 hunks ([`venv-next-patch-dev358.txt`](results/r/venv-next-patch-dev358.txt)).

**Check:** `python -c "import vllm; print(vllm.__version__)"` prints `0.35.0rc1.dev272+g98c7ff973`.

## 3. Patch 01: the sm80 kernels

[`patches/01-snailbrainx-sm80.diff`](patches/01-snailbrainx-sm80.diff) is snailbrainx's `patches/sm80.diff` at commit `c6db5b56c`, unchanged. It was made against the `vllm/vllm-openai:qwen4` image; on our build it applies with offsets and one fuzzy hunk. Keep the original files, so you can roll back:

```bash
REPO=/path/to/cmp170hx-vllm-qwen4-35b-a3b                 # this repository
cd /opt/qwen4/venv/lib/python3.12/site-packages
sha256sum -c "$REPO/patches/manifest/vllm-before-01.sha256"
tar czf /root/sm80-orig.tgz $(awk '{print $2}' "$REPO/patches/manifest/vllm-before-01.sha256")
patch -p1 --dry-run < "$REPO/patches/01-snailbrainx-sm80.diff" && patch -p1 < "$REPO/patches/01-snailbrainx-sm80.diff"
sha256sum -c "$REPO/patches/manifest/vllm-after-01.sha256"
```

**Check:** both `sha256sum -c` runs report OK for all 10 files. Rollback: `tar xzf /root/sm80-orig.tgz` in the same directory.

## 3b. Patch 04 and the patch sets (production since 12-08)

[`patches/04-snailbrainx-sm80-v4.diff`](patches/04-snailbrainx-sm80-v4.diff) is snailbrainx's `patches/sm80.diff` at commit `fe4228b`, unchanged. It replaces patch 01, so it goes onto the original files, not on top of 01. Both versions are kept as patch sets, and the profile picks one with `PATCHSET` ([patches](patches/README.md#patch-sets-01-or-04-at-start)). From an install with patch 01 applied (step 3), with the originals in `/root/sm80-orig.tgz`:

```bash
V=/opt/qwen4/venv/lib/python3.12/site-packages/vllm; P=/opt/qwen4/patchsets; mkdir -p $P
F=$(awk '{sub("^vllm/", "", $2); print $2}' "$REPO/patches/manifest/patchset-v1.sha256")
(cd $V && tar czf $P/v1.tgz $F && sha256sum $F > $P/v1.sha)                 # patch set v1 = patch 01
T=$(mktemp -d); tar xzf /root/sm80-orig.tgz -C $T                          # the originals of patch 01's files
for f in model_executor/layers/fused_moe/experts/fused_humming_moe.py v1/worker/gpu/spec_decode/dflash/utils.py; do
  mkdir -p $T/vllm/$(dirname $f); cp -p $V/$f $T/vllm/$f; done              # the two files only 04 changes
(cd $T/vllm && patch -p1 -F3 < "$REPO/patches/04-snailbrainx-sm80-v4.diff")
F4="$F models/qwen4_exp/nvidia/sm80_marlin_v3.py"
(cd $T/vllm && tar czf $P/v4.tgz $F4 && sha256sum $F4 > $P/v4.sha)         # patch set v4 = patch 04
cp "$REPO/config/patchset.sh" /opt/qwen4/ && /opt/qwen4/patchset.sh v4
```

**Check:** `patchset.sh v4` prints `patchset v4 applied`, and `sed 's#  vllm/#  #' "$REPO/patches/manifest/patchset-v4.sha256" | (cd $V && sha256sum -c)` reports OK for all 13 files. `/opt/qwen4/patchset.sh v1` goes back. `start.sh` calls it by itself when the profile sets `PATCHSET`.

## 4. Model

1. **Download** [`Beling86/Qwen4-35B-A3B-W8A8-INT8`](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8) and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) to `/opt/qwen4/models/`.
   - [`tools/models/download.sh`](tools/models/download.sh) uses the hf CLI.
   - [`dl2.sh`](tools/models/dl2.sh) refetches missing or short files with aria2c and checks every LFS file's sha256 (lists from [`fetch.py`](tools/models/fetch.py)).
   - [`dl_fp8.sh`](tools/models/dl_fp8.sh) does the same from ModelScope (lists from [`msfetch.py`](tools/models/msfetch.py)).
2. **Add the vision tower:**
   ```bash
   M=/opt/qwen4/models
   /opt/qwen4/venv/bin/python tools/models/make_vision_dir.py $M/Qwen4-35B-A3B-W8A8-INT8 $M/Qwen4-35B-A3B-FP8 $M/Qwen4-35B-A3B-W8A8-INT8-vision
   ```
   This links every file of the W8A8 build and adds Qwen's 333 vision tensors (0.9 GB) with the matching config and index. **Check:** it prints `333 visual tensors, 0.89 GB`.
3. **Apply the uncensored edit** (optional; production ran it from 12-05 to 12-07 and runs the stock weights since):
   ```bash
   cd tools/models && ./unc_build.sh       # build_unc.py edits, shards, assemble
   ```
   - [`build_unc.py`](tools/models/build_unc.py) reads only the edited tensors of [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) (layers 8–33) by HTTP range requests.
   - It checks that each edit is rank 2, and checks its INT8 quantizer against Beling86's on an unedited layer first ([`unc-build.log`](results/logs/unc-build.log)).
   - It writes the rewritten shards to `…-W8A8-INT8-unc`. Everything else, including `…-unc-vision`, is links to the step-2 folders.
   - It runs on the CPU in about 15 minutes and writes six 4.8 GB shards (29 GB).

   **Check:** `build.log` in `/opt/qwen4/work/unc` ends with `assembled …`, and the refusal check ([`bench/refusal_check.py`](bench/refusal_check.py)) drops from about 95/100 to 1–3/100.
4. **Production since 12-08: Qwen's FP8 checkpoint with the MTP update and our encoder.** Qwen replaced the MTP head on 12-07 (commit `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`, shards 31–33 only). A download from before that date needs those three shards again. [`prep_n4.sh`](bench/runs/n4/prep_n4.sh) builds the folder; by hand:
   ```bash
   M=/opt/qwen4/models; F=$M/Qwen4-35B-A3B-FP8; W=$M/Qwen4-35B-A3B-W8A8-INT8; D=$M/Qwen4-35B-A3B-FP8-prod-mtp1207
   mkdir -p $D && for f in $F/*; do ln -s $f $D/; done
   for i in 31 32 33; do f=model-000$i-of-00033.safetensors; rm $D/$f
     curl -fL -o $D/$f https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c/$f; done
   rm $D/encoding_qwen4.py && cp -p $W/encoding_qwen4.py $D/               # patches 02 and 03 (step 5 first)
   for f in tokenizer_config.json video_preprocessor_config.json tokenizer-compat; do [ -e $D/$f ] || ln -s $W/$f $D/; done
   ```
   **Check:** the three shards' sha256 are `24af2a29…`, `3673dc5c…` and `59865f32…` (full values in `prep_n4.sh`), and `grep -c "If none of the available tools fits" $D/encoding_qwen4.py` prints 1 or more.
5. **Download the drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) to `/opt/qwen4/models/Qwen4-35B-A3B-Dflash2` (0.8 GB).

## 5. Patches 02 and 03: the chat encoder

Both edit `encoding_qwen4.py` in the W8A8 folder. The `-vision`, `-unc` and `-unc-vision` folders link to that file, so they all get it.

```bash
python3 "$REPO/patches/02-effort-compat.py" /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8
python3 "$REPO/patches/03-tool-fit-hint.py" /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8
cd /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8 && sha256sum -c "$REPO/patches/manifest/encoder.sha256"
```

- **02** maps `medium` to `high` and `none`/`minimal` to `off`, and makes `enable_thinking: false` mean `off`. It prints the mapping as a self-test.
- **03** appends the tool-fit line to the system prompt when a request offers tools.

Both keep the file's CRLF line endings and save the previous version (`.orig`, `.pre-toolhint`).

**Check:** the manifest reports the original file, the file after 02, and the file after 03 as OK.

## 6. Serve

1. Copy [`config/start.sh`](config/start.sh), [`config/patchset.sh`](config/patchset.sh) and [`config/warmup.py`](config/warmup.py) to `/opt/qwen4/`.
2. Copy [`config/prod.env`](config/prod.env) to `/etc/qwen4/prod.env`, then `ln -sfn /etc/qwen4/prod.env /etc/qwen4/active.env`.
3. Install the units from [`config/systemd/`](config/systemd/) (with the `qwen4-server.service.d/restart.conf` drop-in) and [`config/qwen4.logrotate`](config/qwen4.logrotate) as `/etc/logrotate.d/qwen4`.
4. Run `systemctl daemon-reload && systemctl enable --now qwen4-prod-at-boot qwen4-server qwen4-warmup`.

The units do three things:
- `qwen4-prod-at-boot` points `active.env` at `prod.env` before every start, so a test profile left behind by a crash never comes up after a reboot;
- `qwen4-server` restarts on failure (3 tries in 15 minutes);
- `qwen4-warmup` sends one request of each shape after every start.

The first start takes several minutes: weights, CUDA-graph capture, and Triton kernels compiled on first use. With the table in RAM (production since 12-08), later starts take about 6 minutes to health; with the table on disk they took about 2.5.

**Check**, in order:
1. `curl -s localhost:18020/health` returns 200, and `tail -1 /var/log/qwen4-warmup.log` says `warmup done in …`.
2. The server log shows `max_num_batched_tokens=16384` and a KV pool of about 764K tokens (BF16 KV, production since 12-08; 1.37–1.39M with FP8 KV on W8A8).
3. [`bench/func_check.py`](bench/func_check.py) `18020`: `FUNC ALL PASS`.
4. [`bench/multiturn_check.py`](bench/multiturn_check.py) `18020 2 20000`: `MULTITURN ALL PASS`.
5. [`bench/tool_stream_check.py`](bench/tool_stream_check.py) `NAME 18020 48 4`: `TOOLSTREAM PASS`.
6. [`bench/effort_check.py`](bench/effort_check.py) `18020`: `EFFORT CHECK PASS`.
7. [`bench/vision_check.py`](bench/vision_check.py) `18020`: `VISION PASS`.
8. [`bench/agent_check.py`](bench/agent_check.py) `18020 5 4`: 95 or more of 100 solved, 0 protocol faults.

Then measure: [`bench/runs/round.sh`](bench/runs/round.sh) runs a full round (prefill 1K–250K, code and copy decode, 4 and 8 users) that compares with [`results/r/`](results/r/). [`bench/runs/quality.sh`](bench/runs/quality.sh) runs the quality suite through [`qeval/`](qeval/).

## Settings that mattered

| Setting | Why |
|---|---|
| `MOE_BACKEND=humming` | INT8 experts as W8A16: 2–10% faster prefill than Triton's true W8A8, same decode, lower error |
| `MNBT=16384` + `--enable-chunked-prefill` | the default 2K batch leaves half the prefill speed unused with speculative decoding on; 32K costs KV pool and slows 64K prompts |
| `KV_DTYPE=` (BF16), `MAX_LEN=524288`, `GPU_UTIL=0.95` | since 12-08: 4% faster than FP8 KV at 1M on the FP8 weights, 11% after documents, 9% at 16 users. Until then `fp8` and `1048576`, 1M context and a 1.39M-token pool |
| `IDX_DTYPE=bf16` | the FP8 QSA indexer cache is rejected below sm89 |
| `MTP_N=3`, no `SPEC_JSON` | since 12-08: Qwen's updated MTP head beat DFlash2 k=3 by 4% (copy +17%, documents +8%, code −3.5%). Until then `SPEC_JSON={"method":"dflash",…,"num_speculative_tokens":3,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"bfloat16"}` with `MTP_N=0`: DFlash2 k=3 was 8–14% faster than the old MTP-2 head. Its own backend and KV dtype keep the drafter off FlashInfer, which would need `nvcc` |
| `ENGRAM={"disk_offload":false}` | since 12-08: Qwen's 20.5 GB FP8 table in host RAM, +32–39% prefill. Until then `true`: the 38 GB BF16 table read from the files per step, because it does not fit in 48 GB of RAM |
| `PATCHSET=v4` | the sm80 patch the profile was measured with, put in place at every start |
| `LANG_ONLY=0` with the `-vision` folder | vision costs 0.85 GB of VRAM and no measurable speed |
| `MAX_SEQS=16` | since night 3: +38% for 16 users |
