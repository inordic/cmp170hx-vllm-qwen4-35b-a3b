#!/bin/bash
# Qwen4-35B-A3B launcher. Every knob comes from the environment (EnvironmentFile=/etc/qwen4/active.env).
set -u
. /opt/qwen4/venv/bin/activate
# PATCHSET=v1|v4: the sm80 patch set this profile runs on (see /opt/qwen4/patchset.sh)
if [ -n "${PATCHSET:-}" ]; then /opt/qwen4/patchset.sh "$PATCHSET" || exit 1; fi
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-2400}
args=( "$MODEL"
  --served-model-name ${SERVED:-qwen4-35b-a3b}
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18020}"
  --trust-remote-code --dtype bfloat16
  --max-model-len "${MAX_LEN:-262144}"
  --gpu-memory-utilization "${GPU_UTIL:-0.92}"
  --max-num-seqs "${MAX_SEQS:-8}"
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 )
[ -n "${LANG_ONLY:-1}" ] && [ "${LANG_ONLY:-1}" = 1 ] && args+=( --language-model-only )
[ -n "${KV_DTYPE:-}" ] && args+=( --kv-cache-dtype "$KV_DTYPE" )
args+=( --attention-config "{\"indexer_kv_dtype\":\"${IDX_DTYPE:-bf16}\"}" )
[ -n "${MOE_BACKEND:-}" ] && args+=( --kernel-config "{\"moe_backend\":\"$MOE_BACKEND\"}" )
[ -n "${ENGRAM:-}" ] && args+=( --engram-config "$ENGRAM" )
# SPEC_JSON (e.g. a DFlash2 drafter) overrides the built-in MTP head
if [ -n "${SPEC_JSON:-}" ]; then args+=( --speculative-config "$SPEC_JSON" )
elif [ "${MTP_N:-3}" -gt 0 ]; then args+=( --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_N:-3},\"index_share_for_mtp_iteration\":true}" ); fi
[ "${PREFIX_CACHE:-1}" = 1 ] && args+=( --enable-prefix-caching ) || args+=( --no-enable-prefix-caching )
[ -n "${MNBT:-}" ] && args+=( --max-num-batched-tokens "$MNBT" )
args+=( ${EXTRA_ARGS:-} )
echo "=== $(date -u +%FT%T) start: vllm serve ${args[*]}"
exec vllm serve "${args[@]}"
