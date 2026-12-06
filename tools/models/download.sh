#!/bin/bash
set -u
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
H=/opt/qwen4/tools/bin/hf
for r in Beling86/Qwen4-35B-A3B-W8A8-INT8 Qwen/Qwen4-35B-A3B-FP8; do
  n=${r#*/}; t0=$(date +%s); echo "$(date -u +%T) start $r"
  $H download $r --local-dir /opt/qwen4/models/$n --max-workers 20 > /root/tune/q4/dl-$n.log 2>&1; rc=$?
  echo "$(date -u +%T) done $r rc=$rc in $(( $(date +%s)-t0 )) s, $(du -sh /opt/qwen4/models/$n | cut -f1)"
done
