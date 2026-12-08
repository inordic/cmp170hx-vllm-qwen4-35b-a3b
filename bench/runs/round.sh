#!/bin/bash
# Qwen4 test round: round.sh NAME ENVFILE [quick|full|startonly]. Starts qwen4-server with ENVFILE (localhost),
# waits for health, cools the card, runs the benchmarks, logs one-line results to /root/tune/q4/SUMMARY.md.
set -u
N=$1; ENVF=$2; MODE=${3:-quick}
T=/root/tune/q4/r; mkdir -p $T; cd /root/tune
S=/root/tune/q4/SUMMARY.md; PY=/opt/qwen4/venv/bin/python; LOG=/var/log/qwen4-server.log
log() { echo "- $(date -u +%T) $*" | tee -a $S; }
hostrss() { ps -eo rss,args | grep -E "[v]llm|[E]ngineCore" | awk "{s+=\$1} END {printf \"%.1f GiB\", s/1048576}"; }

start_env() {
  local t0 L0; t0=$(date +%s); touch $LOG; L0=$(wc -l < $LOG)
  systemctl stop qwen4-server 2>/dev/null
  while ss -ltn | grep -q ":18020 " || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do
    sleep 3; [ $(( $(date +%s)-t0 )) -gt 300 ] && { echo "GPU/port not free after 5 min"; return 2; }; done
  ln -sf $ENVF /etc/qwen4/active.env; systemctl start qwen4-server
  until curl -sf -o /dev/null http://127.0.0.1:18020/health; do
    sleep 5
    if ! systemctl is-active -q qwen4-server; then
      echo "START FAILED: $(tail -n +$L0 $LOG | grep -a -E "Error|error|Exception|exceeds|not supported" | grep -v -i warn | tail -3 | cut -c1-400 | tr "\n" " ")"; return 2; fi
    [ $(( $(date +%s)-t0 )) -gt ${START_TIMEOUT:-2700} ] && { echo "not healthy after 45 min"; return 2; }
  done
  tail -n +$L0 $LOG > $T/$N-startlog.txt
  echo "up after $(( $(date +%s)-t0 )) s; $(grep -a -o -E "GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x|Model loading took [0-9.]+ GiB" $T/$N-startlog.txt | tr "\n" " ")| GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) | host RSS $(hostrss)"
}
cool() {
  local c0=$(date +%s)
  until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)" -le 50 ] && [ "$(nvidia-smi --query-gpu=temperature.memory --format=csv,noheader,nounits)" -le 58 ]; do
    sleep 10; [ $(( $(date +%s)-c0 )) -gt 600 ] && break; done
}
exact() {  # SIZES RUNS
  local e; e=$(PERF_SIZES=$1 $PY -I perf_exact.py $N 18020 $(grep ^MODEL= $ENVF | cut -d= -f2) $2 256 2>&1); echo "$e" >> $T/$N-exact.txt
  log "[$N] exact (prefill tok/s, decode after it): $(echo "$e" | grep -E "^\| \| " | awk -F"|" "{gsub(/ /,\"\",\$3); gsub(/ /,\"\",\$4); split(\$5,a,\" \"); gsub(/ /,\"\",\$6); printf \"%s: %s %s tg %s; \", \$3, \$4, a[1], \$6}")"
  echo "$e" | grep -q -i -E "Traceback|Error" && log "[$N] exact ERROR: $(echo "$e" | grep -E "Error" | tail -1 | cut -c1-300)"
}

log "### [$N] env $ENVF: $(grep -v "^#" $ENVF | tr "\n" " ")"
if [ "${REUSE:-0}" = 1 ] && [ "$(readlink /etc/qwen4/active.env)" = "$ENVF" ] && curl -sf -o /dev/null http://127.0.0.1:18020/health; then
  log "[$N] reusing the running server"
else
  o=$(start_env); log "[$N] $o"; echo "$o" | grep -q "up after" || exit 2
fi
[ "$MODE" = startonly ] && exit 0
cool; log "[$N] cooled: GPU $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) C / HBM $(nvidia-smi --query-gpu=temperature.memory --format=csv,noheader,nounits) C, power limit $(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,temperature.memory,utilization.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 1000 > $T/clocks-$N.csv & SMI=$!
if [ "$MODE" = full ]; then exact 1024,4096,16384,65536,131072,250000 2; else exact ${SIZES:-1024,4096,16384,65536} 2; fi
c=$(python3 -I decode_code.py $N 18020 768 2>&1); echo "$c" > $T/$N-code.txt; log "[$N] code: $(echo "$c" | grep "^| " | cut -d"|" -f3,4)"
c=$(python3 -I copy_decode.py $N 18020 2>&1); echo "$c" > $T/$N-copy.txt; log "[$N] copy: $(echo "$c" | grep "^| " | cut -d"|" -f3,4)"
for s in u4-1024 u8-1024; do o=$(python3 -I conc_stagger.py $N 18020 $s 90 2>&1); echo "$o" >> $T/$N-conc.txt; log "[$N] conc $s: $(echo "$o" | grep "^| " | cut -d"|" -f5,7,8,9)"; done
if [ "$MODE" = full ]; then
  m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1); echo "$m" > $T/$N-multi.txt; log "[$N] multiturn: $(echo "$m" | tail -1); $(echo "$m" | grep "prefix cache")"
  f=$(python3 -I func_check.py 18020 2>&1); echo "$f" > $T/$N-func.txt; log "[$N] func: $(echo "$f" | tail -1)"
  t=$(python3 -I tool_stream_check.py $N 18020 48 4 2>&1); echo "$t" > $T/$N-tools.txt; log "[$N] $(echo "$t" | grep "^| " | cut -d"|" -f3-7) $(echo "$t" | tail -1)"
fi
kill $SMI 2>/dev/null
python3 - $T/clocks-$N.csv <<"PY" | while read -r l; do log "[$N] $l"; done
import csv, statistics, sys, collections
rows = [r for r in csv.reader(open(sys.argv[1])) if len(r) == 7]
b = [r for r in rows if float(r[5]) >= 50]
names = {0x4: "power cap", 0x20: "SW thermal", 0x40: "HW thermal", 0x8: "HW slowdown", 0x80: "power brake"}
cnt = collections.Counter(nm for r in b for bit, nm in names.items() if int(r[6], 16) & bit)
if b: print(f"GPU busy {len(b)} s: SM median {statistics.median(float(r[0]) for r in b):.0f} MHz, power median {statistics.median(float(r[2]) for r in b):.0f} W, GPU max {max(float(r[3]) for r in b):.0f} C, HBM max {max(float(r[4]) for r in b):.0f} C; throttle: " + (", ".join(f"{k} {100*v/len(b):.0f}%" for k, v in cnt.most_common()) or "none"))
PY
log "[$N] ROUND DONE ($MODE)"
