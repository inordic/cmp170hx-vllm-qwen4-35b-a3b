#!/bin/bash
# vis.sh NAME ENV - start, vision check, quick round on the same server
N=$1; E=$2; S=/root/tune/q4/SUMMARY.md
/root/tune/q4/round.sh $N /etc/qwen4/$E.env startonly || exit 2
echo "- $(date -u +%T) [$N] $(/opt/qwen4/venv/bin/python /root/tune/q4/vision_check.py 18020 2>&1 | tail -1)" >> $S
REUSE=1 /root/tune/q4/round.sh $N /etc/qwen4/$E.env quick
