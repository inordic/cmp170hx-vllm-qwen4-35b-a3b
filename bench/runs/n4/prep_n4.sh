#!/bin/bash
# prep_n4.sh - 2026-12-08, night 4.
# Builds everything the night-4 search needs, without touching the running server:
#   1. patch sets v1 (snailbrainx sm80 of 12-04, what production runs) and v4 (12-08) as tarballs + sha manifests,
#      and /opt/qwen4/patchset.sh, which start.sh calls when the env file names PATCHSET
#   2. start.sh: PATCHSET hook; round.sh: START_TIMEOUT; prod.env: PATCHSET=v1 (what is on disk now, no restart)
#   3. model folders: Qwen's official FP8 with our encoder (patches 02+03), the same with Qwen's MTP update of 12-07,
#      and our W8A8 with the MTP update grafted in
#   4. env files for every variant
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; M=/opt/qwen4/models; P=/opt/qwen4/patchsets
V=/opt/qwen4/venv/lib/python3.12/site-packages/vllm; PY=/opt/qwen4/venv/bin/python
S=$Q/SUMMARY.md
log() { echo "- $(date -u +%T) [n4-prep] $*" | tee -a $S; }
die() { log "FAILED: $*"; exit 1; }
mkdir -p $N $P

FILES="model_executor/kernels/linear/cute_dsl/_skinny_gemm.py
model_executor/layers/fused_moe/experts/fused_humming_moe.py
model_executor/models/config.py
model_executor/models/qwen3_dflash2.py
models/qwen4_exp/nvidia/hyperconnection.py
models/qwen4_exp/nvidia/low_latency_gemm.py
models/qwen4_exp/nvidia/model.py
models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py
models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
models/qwen4_exp/nvidia/ops/hc.py
models/qwen4_exp/nvidia/ops/qsa.py
v1/worker/gpu/spec_decode/dflash/utils.py"

# 1. patch sets
if [ ! -f $P/v1.tgz ]; then
  (cd $V && tar czf $P/v1.tgz $FILES && sha256sum $FILES > $P/v1.sha) || die "v1 tarball"
fi
if [ ! -f $P/v4.tgz ]; then
  T=$(mktemp -d); tar xzf $Q/sm80-orig.tgz -C $T || die "orig tarball"
  for f in model_executor/layers/fused_moe/experts/fused_humming_moe.py v1/worker/gpu/spec_decode/dflash/utils.py; do
    mkdir -p $T/vllm/$(dirname $f); cp -p $V/$f $T/vllm/$f; done
  (cd $T/vllm && patch -p1 -F3 --no-backup-if-mismatch < /root/tune/sm80-v4.diff > $N/patch-v4.txt 2>&1) || die "v4 patch: $(tail -3 $N/patch-v4.txt)"
  (cd $T/vllm && tar czf $P/v4.tgz $FILES models/qwen4_exp/nvidia/sm80_marlin_v3.py && \
     sha256sum $FILES models/qwen4_exp/nvidia/sm80_marlin_v3.py > $P/v4.sha) || die "v4 tarball"
  rm -rf $T
fi
cp -p /root/tune/sm80-v4.diff $P/sm80-v4-snailbrainx-fe4228b.diff
cat > /opt/qwen4/patchset.sh.new <<'EOF'
#!/bin/bash
# patchset.sh NAME - make the vLLM install carry patch set NAME (/opt/qwen4/patchsets/NAME.tgz + NAME.sha):
# v1 = snailbrainx sm80 diff of 2026-12-04 (c6db5b5), v4 = the one of 2026-12-08 (fe4228b). Idempotent; start.sh calls it
# when the env file sets PATCHSET, so a profile always starts on the files it was measured with (also at boot).
set -u
P=/opt/qwen4/patchsets; V=/opt/qwen4/venv/lib/python3.12/site-packages/vllm
[ -f "$P/$1.tgz" ] && [ -f "$P/$1.sha" ] || { echo "patchset: no $P/$1.tgz"; exit 1; }
if (cd $V && sha256sum -c --quiet "$P/$1.sha" >/dev/null 2>&1); then echo "patchset $1 in place"; exit 0; fi
tar xzf "$P/$1.tgz" -C $V || exit 1
while read -r _ f; do rm -f "$(dirname "$V/$f")/__pycache__/$(basename "$f" .py)".*.pyc; done < "$P/$1.sha"
(cd $V && sha256sum -c --quiet "$P/$1.sha") && echo "patchset $1 applied"
EOF
chmod +x /opt/qwen4/patchset.sh.new && mv /opt/qwen4/patchset.sh.new /opt/qwen4/patchset.sh
/opt/qwen4/patchset.sh v1 | grep -q "v1 in place" || die "the files on disk are not v1"
log "patch sets: v1 ($(wc -l < $P/v1.sha) files, matches the install), v4 ($(wc -l < $P/v4.sha) files; $(grep -c succeeded $N/patch-v4.txt) hunks with offset/fuzz: $(grep -o "with fuzz [0-9]" $N/patch-v4.txt | sort | uniq -c | tr -s " " | tr "\n" " "))"

# 2. start.sh hook, round.sh timeout, prod.env
if ! grep -q PATCHSET /opt/qwen4/start.sh; then
  cp -p /opt/qwen4/start.sh /opt/qwen4/start.sh.pre-patchset
  awk '{print} /^\. \/opt\/qwen4\/venv\/bin\/activate/{print "# PATCHSET=v1|v4: the sm80 patch set this profile runs on (see /opt/qwen4/patchset.sh)"; print "if [ -n \"${PATCHSET:-}\" ]; then /opt/qwen4/patchset.sh \"$PATCHSET\" || exit 1; fi"}' \
    /opt/qwen4/start.sh > /opt/qwen4/start.sh.new && chmod +x /opt/qwen4/start.sh.new && mv /opt/qwen4/start.sh.new /opt/qwen4/start.sh
fi
grep -q "patchset.sh" /opt/qwen4/start.sh || die "start.sh hook"
if ! grep -q START_TIMEOUT $Q/round.sh; then
  sed 's/-gt 2700 \]/-gt ${START_TIMEOUT:-2700} ]/' \
    $Q/round.sh > $Q/round.sh.new && chmod +x $Q/round.sh.new && mv $Q/round.sh.new $Q/round.sh
fi
grep -q START_TIMEOUT $Q/round.sh || die "round.sh timeout"
grep -q "^PATCHSET=" $E/prod.env || { cp -p $E/prod.env $E/prod-pre-n4.env; echo "PATCHSET=v1" >> $E/prod.env; }
log "start.sh runs patchset.sh when PATCHSET is set; prod.env now names PATCHSET=v1 (already on disk; backup prod-pre-n4.env)"

# 3a. Qwen's FP8 checkpoint with our encoder (02 effort names + 03 tool-fit line) and the tokenizer files our copy lacks
F=$M/Qwen4-35B-A3B-FP8; W=$M/Qwen4-35B-A3B-W8A8-INT8; D=$M/Qwen4-35B-A3B-FP8-prod
if [ ! -d $D ]; then
  mkdir -p $D; for f in $F/*; do ln -s $f $D/; done
  rm -f $D/encoding_qwen4.py; cp -p $W/encoding_qwen4.py $D/encoding_qwen4.py
  for f in tokenizer_config.json video_preprocessor_config.json tokenizer-compat; do [ -e $D/$f ] || ln -s $W/$f $D/; done
fi
cmp -s $D/encoding_qwen4.py $W/encoding_qwen4.py && grep -q "If none of the available tools fits the request" $D/encoding_qwen4.py || die "FP8-prod encoder check"
log "model folder $D: Qwen FP8 weights + production encoder/tokenizer files"

# 3b. the same with Qwen's MTP update (FP8 repo commit aeea6b3, 2026-12-07): shards 31-33 replaced, index unchanged
R8=aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c; SH=$M/Qwen4-35B-A3B-FP8-mtp1207-shards; D2=$M/Qwen4-35B-A3B-FP8-prod-mtp1207
mkdir -p $SH
declare -A OID=([31]=24af2a2940a18bda08409d2be50d53778b8ddacc9d11d403b0a95441a05e6f8d [32]=3673dc5c3af753b83c52a1e654b7c5fd2337f9d8d43b5d90b406050f73293c6e [33]=59865f32c67e822cb00fec3e8ba42fc2c5e151618d2d912c725619882c13ff58)
for i in 31 32 33; do
  f=model-000$i-of-00033.safetensors
  if [ ! -f $SH/$f.ok ]; then
    curl -sfL --retry 5 -C - -o $SH/$f "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/$R8/$f" || die "download $f"
    [ "$(sha256sum $SH/$f | cut -d" " -f1)" = "${OID[$i]}" ] || die "sha256 $f"
    touch $SH/$f.ok
  fi
done
if [ ! -d $D2 ]; then
  mkdir -p $D2; for f in $D/*; do b=$(basename $f); case $b in model-0003[123]-of-00033.safetensors) ln -s $SH/$b $D2/$b;; *) ln -s $(readlink -f $f) $D2/$b;; esac; done
fi
log "model folder $D2: FP8 + Qwen's MTP update (3 shards, sha256 verified)"

# 3c. our W8A8 with the MTP update grafted in
D3=$M/Qwen4-35B-A3B-W8A8-INT8-vision-mtp1207
if [ ! -f $D3/.graft-ok ]; then
  $PY -I $N/graft_mtp.py $M/Qwen4-35B-A3B-W8A8-INT8-vision $D3 > $N/graft.txt 2>&1 && grep -q "GRAFT DONE" $N/graft.txt || die "graft: $(tail -3 $N/graft.txt)"
  touch $D3/.graft-ok
fi
log "model folder $D3: W8A8 + Qwen's MTP update grafted ($(grep -E "fetched|differ" $N/graft.txt | tr "\n" " "))"

# 4. env files (all from prod.env; one change each, listed in the name)
V4="PATCHSET=v4
QWEN4_DRAFT_LM_HEAD_MARLIN=i8_hybrid
QWEN4_DRAFT_MLP_MARLIN=w8
QWEN4_TARGET_LM_HEAD_MARLIN=off
QWEN4_TARGET_ATTN_W8A16=0
VLLM_MARLIN_USE_ATOMIC_ADD=1"
mk() {  # NAME K(spec) then sed expressions
  local n=$1 k=$2; shift 2
  grep -v -E "^(PATCHSET|SPEC_JSON|MTP_N)=" $E/prod.env > $E/$n.env
  if [ "${k#mtp}" != "$k" ]; then echo "MTP_N=${k#mtp}" >> $E/$n.env
  else echo "MTP_N=0" >> $E/$n.env
       echo "SPEC_JSON={\"method\":\"dflash\",\"model\":\"/opt/qwen4/models/Qwen4-35B-A3B-Dflash2\",\"num_speculative_tokens\":$k,\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"bfloat16\"}" >> $E/$n.env; fi
  echo "$V4" >> $E/$n.env
  for s in "$@"; do sed -i "$s" $E/$n.env; done
}
grep -v "^PATCHSET=" $E/prod.env > $E/n4-base.env; echo "PATCHSET=v1" >> $E/n4-base.env
for k in 3 5 7; do mk n4-v4k$k $k; done
log "env files: n4-base (= production, v1), n4-v4k3/k5/k7 (v4 patch set, lossless mode: draft lm_head INT8, draft MLP W8, target untouched)"
log "PREP DONE"
