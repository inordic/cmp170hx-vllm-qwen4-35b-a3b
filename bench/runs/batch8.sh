#!/bin/bash
S=/root/tune/q4/SUMMARY.md
for v in v18-1m-vision v20-fp8ple; do
  /root/tune/q4/round.sh $v /etc/qwen4/$v.env startonly || continue
  echo "- $(date -u +%T) [$v] stall pass 1 (cold page cache):" >> $S
  /root/tune/q4/stall.sh $v $v
  echo "- $(date -u +%T) [$v] stall pass 2 (warm):" >> $S
  /root/tune/q4/stall.sh $v $v
  echo "- $(date -u +%T) [$v] page cache now $(awk "/^Cached:/{printf \"%.1f GB\", \$2/1e6}" /proc/meminfo)" >> $S
done
echo "BATCH8 DONE" >> $S
