#!/bin/bash
# sampler.sh NAME - steps/s with greedy vs sampled decoding on the running server (sampler cost per step)
N=$1; S=/root/tune/q4/SUMMARY.md; cd /root/tune
for t in 0 0.6; do
  out=$(TEMP=$t REPS=1 python3 -I decode_temp.py $N-sampler 18020 768 2>&1 | grep "decode tok/s")
  tg=$(echo "$out" | sed -E "s/.*median ([0-9.]+).*/\1/"); al=$(echo "$out" | sed -E "s/.*acceptance length ([0-9.]+).*/\1/")
  echo "- $(date -u +%T) [$N] sampler temp $t: decode $tg tok/s, acceptance $al, steps/s $(python3 -c "print(round($tg/$al,1))")" >> $S
done
