#!/bin/bash
r=Qwen/Qwen4-35B-A3B-FP8; d=/opt/qwen4/models/Qwen4-35B-A3B-FP8; mkdir -p $d; t0=$(date +%s)
for i in 1 2 3; do
  echo "$(date -u +%T) fp8 pass $i: $(python3 /root/tune/q4/msfetch.py $r $d)"
  grep -q https $d.aria2 || break
  aria2c -i $d.aria2 -j 4 -x 8 -s 8 -k 32M --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
    --continue=true --max-tries=30 --retry-wait=5 --summary-interval=0 --console-log-level=warn >> /root/tune/q4/aria-fp8.log 2>&1
done
echo "$(date -u +%T) fp8 fetched in $(( $(date +%s)-t0 )) s: $(python3 /root/tune/q4/msfetch.py $r $d)"
cd $d && sha256sum -c --quiet $d.sha256 > /root/tune/q4/sha-fp8.log 2>&1; echo "$(date -u +%T) sha256 Qwen4-35B-A3B-FP8: rc=$? $(grep -c FAILED /root/tune/q4/sha-fp8.log) failed; $(du -sh $d | cut -f1)"
