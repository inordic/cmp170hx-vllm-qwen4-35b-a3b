#!/bin/bash
while systemctl is-active -q q4-batch4; do sleep 15; done
S=/root/tune/q4/SUMMARY.md
/root/tune/q4/vis.sh v20-fp8ple v20-fp8ple
/root/tune/q4/stall.sh v20-fp8ple v20-fp8ple
/opt/qwen4/venv/bin/python -I /root/tune/q4/needle_long.py 18020 /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-fp8ple 250000,900000 2>&1 | grep -E "needle|corpus|NEEDLE" | sed "s/^/- $(date -u +%T) [v20-fp8ple] /" >> $S
/root/tune/q4/stall.sh v16-1m-fp8kv v16-1m-fp8kv
echo "BATCH5 DONE" >> $S
