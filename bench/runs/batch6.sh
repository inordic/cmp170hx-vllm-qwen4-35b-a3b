#!/bin/bash
while systemctl is-active -q q4-batch5; do sleep 15; done
S=/root/tune/q4/SUMMARY.md
/root/tune/q4/round.sh v18-1m-vision /etc/qwen4/v18-1m-vision.env startonly
python3 /root/tune/q4/effort_check.py 18020 2>&1 | sed "s/^/- $(date -u +%T) [v18-1m-vision] effort: /" >> $S
/root/tune/q4/sampler.sh v18-1m-vision
echo "BATCH6 DONE" >> $S
