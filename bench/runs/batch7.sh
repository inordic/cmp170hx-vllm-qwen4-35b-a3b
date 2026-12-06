#!/bin/bash
S=/root/tune/q4/SUMMARY.md; cd /root/tune/q4
for v in v20-fp8ple v19-fp8-official; do
  /root/tune/q4/round.sh $v /etc/qwen4/$v.env startonly || continue
  python3 kld_probe.py $v 18020 2>&1 | tail -1 | sed "s/^/- $(date -u +%T) [$v] /" >> $S
done
python3 kld_compare.py v18-1m-vision v18-1m-vision-b v20-fp8ple v19-fp8-official 2>&1 | sed "s/^/- $(date -u +%T) [kld] /" >> $S
echo "BATCH7 DONE" >> $S
