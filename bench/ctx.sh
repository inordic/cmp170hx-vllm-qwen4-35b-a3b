#!/bin/bash
# ctx.sh NAME ENV SIZES - quick round, then the long needle test on the same server
N=$1; E=$2; SZ=$3; S=/root/tune/q4/SUMMARY.md
REUSE=1 /root/tune/q4/round.sh $N /etc/qwen4/$E.env quick || exit 2
o=$(/opt/qwen4/venv/bin/python -I /root/tune/q4/needle_long.py 18020 $(grep ^MODEL= /etc/qwen4/$E.env | cut -d= -f2) $SZ 2>&1 | grep -v -i warn)
echo "$o" > /root/tune/q4/r/$N-needle.txt
echo "$o" | grep -E "^\||NEEDLE|corpus" | while read -r l; do echo "- $(date -u +%T) [$N] needle $l" >> $S; done
