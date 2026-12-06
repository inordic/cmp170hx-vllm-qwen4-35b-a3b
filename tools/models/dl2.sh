#!/bin/bash
# aria2c fetch of the missing files of each repo, then sha256 check of every LFS file.
set -u
for r in Beling86/Qwen4-35B-A3B-W8A8-INT8 Qwen/Qwen4-35B-A3B-FP8; do
  d=/opt/qwen4/models/${r#*/}; mkdir -p $d; t0=$(date +%s)
  echo "$(date -u +%T) fetch $r: $(python3 /root/tune/q4/fetch.py $r $d)"
  aria2c -i $d.aria2 -j 4 -x 8 -s 8 -k 64M --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
    --continue=true --max-tries=20 --retry-wait=5 --summary-interval=0 --console-log-level=warn > /root/tune/q4/aria-${r#*/}.log 2>&1
  echo "$(date -u +%T) aria2c rc=$? in $(( $(date +%s)-t0 )) s; still missing: $(python3 /root/tune/q4/fetch.py $r $d)"
  (cd $d && sha256sum -c --quiet $d.sha256 > /root/tune/q4/sha-${r#*/}.log 2>&1; echo "$(date -u +%T) sha256 ${r#*/}: rc=$? $(grep -c FAILED /root/tune/q4/sha-${r#*/}.log) failed")
  echo "$(date -u +%T) DONE $r $(du -sh $d | cut -f1)"
done
