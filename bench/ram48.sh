#!/bin/bash
# ram48.sh - with 48 GB RAM: TTFT of fresh 4K/16K prompts with the lookup table cold vs preloaded into page cache (prod stays up)
S=/root/tune/q4/SUMMARY.md; cd /root/tune; mkdir -p /root/tune/q4/r
MODEL=$(grep ^MODEL= /etc/qwen4/prod.env | cut -d= -f2)
pid=$(pgrep -f "^VLLM::EngineCore" | head -1); [ -z "$pid" ] && pid=$(pgrep -f EngineCore | head -1)
rb() { awk "/^read_bytes/{print \$2}" /proc/$pid/io; }
cache() { free -g | awk "/^Mem/{print \$6\" GB cache, \"\$3\" GB used\"}"; }
round() {
  for sz in 4096 16384; do
    r0=$(rb); out=$(PERF_SIZES=$sz /opt/qwen4/venv/bin/python -I perf_exact.py ram48-$1 18020 $MODEL 10 16 2>&1); r1=$(rb)
    echo "$out" >> /root/tune/q4/r/ram48-$1.txt
    echo "$out" | grep "^{" | python3 -c "
import sys, json, statistics as st
t=[json.loads(l)[\"ttft\"] for l in sys.stdin]
print(f\"$1 $sz x{len(t)}: TTFT median {st.median(t):.2f} s, min {min(t):.2f}, max {max(t):.2f} | EngineCore disk read {($r1-$r0)/1e9:.2f} GB\")" | sed "s/^/- $(date -u +%T) [ram48] /" >> $S
  done
}
echo "- $(date -u +%T) [ram48] start: $(free -g | awk "/^Mem/{print \$2}") GB RAM, $(cache), EngineCore RSS $(( $(awk "/VmRSS/{print \$2}" /proc/$pid/status) / 1048576 )) GB" >> $S
round cold
t0=$(date +%s); cat /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8/model-000{11..19}-of-00020.safetensors > /dev/null; t1=$(date +%s)
echo "- $(date -u +%T) [ram48] preloaded the 9 lookup-table shards (40.3 GB) in $((t1-t0)) s: $(cache)" >> $S
round warm
echo "- $(date -u +%T) [ram48] RAM48 DONE: $(cache), swap used $(free -g | awk "/^Swap/{print \$3}") GB" >> $S
