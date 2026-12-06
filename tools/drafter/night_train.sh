#!/bin/bash
# Drafter training night, production down. Fine-tunes the RadixArk DFlash2 drafter on our model's own outputs
# (data-n1.jsonl from night_gen.sh), A/B tests it against RadixArk on the production config, and if it is faster and
# passes the 100-task agent certification it becomes production (prod.env, boot-safe). Otherwise production stays on
# RadixArk. Production (prod.env) is running again at the end in every case.
#   1 split data-n1.jsonl -> eval.jsonl (3% holdout by item id) + shuffled train.jsonl in equal chunks of at most
#     ~CHUNK stored tokens (CHUNK from the free disk: the fewer chunks, the fewer export restarts and the better mixed)
#   2 export holdout features (150 samples) and chunk 0
#   3 trainer self-test (2 steps, save, resume 2 steps) and LR pilot (2e-5 / 6e-5 / 2e-4, 60 steps each, holdout eval)
#   4 plan: the export costs more than training, so each chunk is trained for PASSES passes (1-3, in steps of 0.25,
#     each pass reshuffled) while its features are on disk; PASSES is the most that fits before TRAIN_HOURS, estimated
#     from chunk 0's export time and the pilot's training speed
#   5 per chunk export features -> train PASSES passes (resumes fp32 weights + optimizer) -> delete features; stops at
#     TRAIN_HOURS after the start or when the disk is short
#   6 serve radix-k3 (production now), own-k3, own-k4, own-k5 on the production port: func check, code, copy, 8 users,
#     per-position acceptance, tool stream check
#   7 winner rule (same session): own acceptance >= +3% and code >= -2% (noise) and copy >= -3% and 8 users >= -5%
#     (mean of 2 runs); the fastest code wins,
#     then agent_check 100 tasks: >= 95% solved, <= 2 step caps, 0 malformed -> prod.env
set -u
S=/root/tune/q4/SUMMARY.md; D=/root/drafter; L=$D/night_train.log; T=/root/tune/q4/r
PY=/opt/drafter/venv/bin/python; VPY=/opt/qwen4/venv/bin/python
OUT=$D/ckpt-n1; NEW=/opt/qwen4/models/Qwen4-35B-A3B-Dflash2-own; RADIX=/opt/qwen4/models/Qwen4-35B-A3B-Dflash2
# Largest chunk that fits on disk next to the holdout features (20.5 KB per stored token; 35 GB kept free), 3M-15M.
FREE0=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
CHUNK=${CHUNK:-$(( (FREE0 - 35) * 1000000 / 21 ))}; (( CHUNK < 3000000 )) && CHUNK=3000000; (( CHUNK > 15000000 )) && CHUNK=15000000
T0=$(date +%s); DEADLINE=$(( T0 + ${TRAIN_HOURS:-7} * 3600 ))
log() { echo "- $(date -u +%T) [drafter-train] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "warmup done" /var/log/qwen4-warmup.log)
  ln -sfn "$1" /etc/qwen4/active.env
  systemctl reset-failed qwen4-server 2>/dev/null
  systemctl restart qwen4-server
  for i in $(seq 1 120); do
    (( $(grep -c "warmup done" /var/log/qwen4-warmup.log) > n )) && return 0
    sleep 10
  done
  return 1
}
finish() {
  if [ "$(readlink /etc/qwen4/active.env)" != /etc/qwen4/prod.env ] || ! systemctl is-active -q qwen4-server \
     || ! curl -sf -o /dev/null http://127.0.0.1:18020/health; then
    if restart_to /etc/qwen4/prod.env; then log "prod up: $(tail -1 /var/log/qwen4-warmup.log)"
    else log "PROD DID NOT COME BACK - check now"; fi
  fi
  log "prod.env: $(grep ^SPEC_JSON /etc/qwen4/prod.env | grep -o '"model":"[^"]*","num_speculative_tokens":[0-9]'); took $(( ($(date +%s) - T0) / 60 )) min"
  echo "DRAFTER TRAIN DONE" >> $S
}
gpu_free() {
  systemctl stop qwen4-server
  for i in $(seq 1 100); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && return 0; sleep 3; done
  return 1
}
extract() {  # JSONL OUTDIR START END
  [ -f "$2/.done" ] && return 0
  rm -rf "$2"
  $VPY -I extract.py "$1" "$2" "$3" "$4" >> $L 2>&1 && touch "$2/.done"
}
evalline() { grep -E "^EVAL step" "$1" | tail -1; }
al_of() { grep -o "accept_len (block 8) [0-9.]*" <<< "$1" | awk '{print $NF}'; }
trap finish EXIT
cd $D
gpu_free || { log "GPU not free after stopping prod"; exit 1; }
log "START: prod stopped; $(wc -l < data-n1.jsonl) rows in data-n1.jsonl; $(df -h / | awk 'NR==2{print $4}') free; train until $(date -u -d @$DEADLINE +%T)"

# 1 split
$PY -I split.py data-n1.jsonl $CHUNK > chunks.txt 2> split.txt || { log "split failed: $(tail -2 split.txt)"; exit 1; }
mapfile -t CH < chunks.txt
NTRAIN=$(awk '/^TOTAL/{print $2}' split.txt); TOTAL=$(( NTRAIN / 8 ))
log "split: $(tail -1 split.txt) -> ${#CH[@]} chunks (max $CHUNK stored tokens, ${FREE0} GB free), $TOTAL optimizer steps for one epoch"
(( ${#CH[@]} > 0 && TOTAL > 100 )) || { log "too little data"; exit 1; }

# 2 holdout + chunk 0
extract eval.jsonl feat-eval 0 150 || { log "holdout export failed: $(grep -E 'Error|error' $L | tail -1 | cut -c1-300)"; exit 1; }
read -r s e t pf <<< "${CH[0]}"
x0=$(date +%s)
extract train.jsonl feat-c0 "$s" "$e" || { log "chunk 0 export failed: $(grep -E 'Error|error' $L | tail -1 | cut -c1-300)"; exit 1; }
EX0=$(( $(date +%s) - x0 ))
log "exported holdout ($(du -sh feat-eval | cut -f1)) and chunk 0 ($(du -sh feat-c0 | cut -f1)): $(grep "EXTRACT DONE" $L | tail -1)"

# 3 self-test + LR pilot
rm -rf ckpt-selftest
if ! { $PY -I train.py --shards feat-c0 --eval-shards feat-eval --eval-max 4 --out ckpt-selftest --steps 2 --accum 2 \
         --total 4 --skip-eval0 >> $L 2>&1 &&
       $PY -I train.py --shards feat-c0 --eval-shards feat-eval --eval-max 4 --out ckpt-selftest --steps 2 --accum 2 \
         --total 4 --skip-eval0 --resume ckpt-selftest/train_state.pt >> $L 2>&1 &&
       grep -q "TRAIN DONE step 4/4" $L; }; then
  log "trainer self-test failed: $(grep -E 'Error|error' $L | tail -1 | cut -c1-300)"; exit 1
fi
rm -rf ckpt-selftest
log "trainer self-test passed (save + fp32 resume)"
BEST=""; BESTAL=-1; BASE=""
for lr in ${LRS:-2e-5 6e-5 2e-4}; do
  P=$D/pilot-$lr.log
  $PY -I train.py --shards feat-c0 --eval-shards feat-eval --no-save --lr $lr --steps 60 --total 60 --eval-every 1000 \
    $([ -n "$BASE" ] && echo --skip-eval0) > $P 2>&1
  cat $P >> $L
  [ -z "$BASE" ] && { BASE=$(al_of "$(grep "^EVAL step 0:" $P)"); log "holdout before training (RadixArk): $(grep "^EVAL step 0:" $P)"; }
  al=$(al_of "$(grep -E "^EVAL step [1-9]" $P | tail -1)")
  log "pilot lr $lr: $(grep -E "^EVAL step [1-9]" $P | tail -1) $(grep -E "^step 60/" $P | grep -o '[0-9,]* tok/s mem [0-9.]* GiB')"
  [ -n "$al" ] && awk "BEGIN{exit !($al > $BESTAL)}" && { BEST=$lr; BESTAL=$al; }
done
[ -n "$BEST" ] || { log "LR pilot failed: $(grep -E 'Error|error' $L | tail -1 | cut -c1-300)"; exit 1; }
log "pilot winner lr $BEST (holdout accept_len $BESTAL vs $BASE before)"

# 4 plan the passes per chunk
RATE=$(grep -o '[0-9,]* tok/s' $D/pilot-$BEST.log | tail -1 | tr -dc 0-9)
[ -n "$RATE" ] && (( RATE > 500 )) || RATE=4000
read -r s e t pf0 <<< "${CH[0]}"; (( pf0 > 0 )) || pf0=1
(( EX0 >= 60 )) || EX0=${EX0_SEC:-$(( pf0 / 3500 + 180 ))}
SUMT=0; SUMEX=0
for i in "${!CH[@]}"; do
  read -r s e t pf <<< "${CH[$i]}"
  SUMT=$(( SUMT + t )); (( i > 0 )) && SUMEX=$(( SUMEX + EX0 * pf / pf0 ))
done
LEFT=$(( DEADLINE - $(date +%s) ))
PASSES=$(awk -v mx=${PASSES_MAX:-3} -v left=$LEFT -v ex=$SUMEX -v t=$SUMT -v r=$RATE -v n=${#CH[@]} \
  'BEGIN { p = (0.92 * left - ex - n * 150) / (t / r); p = int(p * 4) / 4; if (p > mx) p = mx; if (p < 1) p = 1; print p }')
TOTAL=$(awk -v n=$NTRAIN -v p=$PASSES 'BEGIN { print int(n * p / 8) }')
log "plan: ${#CH[@]} chunks, $SUMT stored tokens; export of the rest ~$(( SUMEX / 60 )) min (chunk 0 took $(( EX0 / 60 )) min), training $RATE tok/s, $(( LEFT / 60 )) min left -> $PASSES passes per chunk, $TOTAL optimizer steps"

# 5 the chunks
rm -rf $OUT
for i in "${!CH[@]}"; do
  if (( $(date +%s) > DEADLINE )); then log "time limit: stopping after $i of ${#CH[@]} chunks"; break; fi
  read -r s e t pf <<< "${CH[$i]}"
  need=$(( t * 21 / 1000000 + 10 ))   # GB: 20.5 KB per stored token + 10 GB margin
  have=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  if [ ! -f feat-c$i/.done ] && (( have < need )); then log "disk: $have GB free, chunk $i needs $need GB - stopping"; break; fi
  extract train.jsonl feat-c$i "$s" "$e" || { log "chunk $i export failed: $(grep -E 'Error|error' $L | tail -1 | cut -c1-300)"; break; }
  args=(--shards feat-c$i --eval-shards feat-eval --out $OUT --lr $BEST --total $TOTAL --epochs $PASSES --eval-every ${EVAL_EVERY:-100000}
        --skip-eval0 --keep-best --best-floor ${BASE:--1})
  [ -f $OUT/train_state.pt ] && args+=(--resume $OUT/train_state.pt)
  C=$D/train-c$i.log
  $PY -I train.py "${args[@]}" > $C 2>&1; rc=$?
  cat $C >> $L
  [ $rc = 0 ] && grep -q "^TRAIN DONE" $C || { log "chunk $i training failed: $(grep -E 'Error|error' $C | tail -1 | cut -c1-300)"; break; }
  log "chunk $((i + 1))/${#CH[@]} ($t tokens): $(evalline $C) | $(grep -E "^step " $C | tail -1 | grep -o '[0-9,]* tok/s mem [0-9.]* GiB')"
  rm -rf feat-c$i
done
[ -f $OUT/model.safetensors ] || { log "no checkpoint beat RadixArk on the holdout (accept_len $BASE) - production stays on RadixArk"; exit 1; }
mkdir -p $NEW
cp $OUT/model.safetensors $OUT/config.json $NEW/ && cp $RADIX/README.md $NEW/ 2>/dev/null; chmod 644 $NEW/*
log "trained drafter -> $NEW: best holdout $(cat $OUT/best.json 2>/dev/null) (before: accept_len $BASE); last: $(grep -E "^EVAL step" $L | tail -1)"

# 6 serving A/B on the production config
perpos() {
  curl -s http://127.0.0.1:18020/metrics | python3 -c '
import re, sys
t = sys.stdin.read()
d = re.search(r"^vllm:spec_decode_num_drafts_total\S* (\S+)", t, re.M)
p = sorted((int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position=\"(\d+)\"[^}]*\} (\S+)", t, re.M))
if d and p:
    n = float(d.group(1))
    print("per-position acceptance " + " ".join(f"{100*v/n:.0f}%" for _, v in p) + f" | drafts {n:.0f} | mean accepted {sum(v for _, v in p)/n:.2f}")
'
}
num() { grep -o -E "$1 [0-9.]+" <<< "$2" | head -1 | awk '{print $NF}'; }
declare -A CODE COPY CONC ACC
variant() {  # NAME MODEL K
  local n=$1 E=/etc/qwen4/ab-$1.env
  sed -E "s#\"model\":\"[^\"]*\"#\"model\":\"$2\"#; s#\"num_speculative_tokens\":[0-9]+#\"num_speculative_tokens\":$3#" \
    /etc/qwen4/prod.env > $E
  /root/tune/q4/round.sh ab-$n $E startonly || { log "$n did not start"; return 1; }
  for w in 1 2; do python3 /opt/qwen4/warmup.py 18020 > /dev/null 2>&1; done
  cd /root/tune
  local f c p u a tl
  f=$(python3 -I func_check.py 18020 2>&1 | tail -1)
  echo "$f" | grep -q "FUNC ALL PASS" || { log "$n func FAILED: $f"; cd $D; return 1; }
  c=$(python3 -I decode_code.py ab-$n 18020 768 2>&1 | grep '^| ' | cut -d'|' -f3,4)
  p=$(python3 -I copy_decode.py ab-$n 18020 2>&1 | grep '^| ' | cut -d'|' -f3,4)
  u=$(python3 -I conc_stagger.py ab-$n 18020 u8-1024 90 2>&1 | grep '^| ' | cut -d'|' -f5,7,8,9)
  u2=$(python3 -I conc_stagger.py ab-$n 18020 u8-1024 90 2>&1 | grep '^| ' | cut -d'|' -f5,7,8,9)  # 8 users is noisy: 2 runs
  a=$(perpos)
  tl=$(python3 -I tool_stream_check.py ab-$n 18020 48 4 2>&1 | tail -1)
  cd $D
  CODE[$n]=$(num "median" "$c"); COPY[$n]=$(num "median" "$p"); CONC[$n]=$(grep -h -o -E "[0-9.]+ tok/s total" <(echo "$u") <(echo "$u2") | awk '{s += $1; n++} END {if (n) printf "%.1f", s / n}')
  ACC[$n]=$(num "mean accepted" "$a")
  log "$n: code $c | copy $p | u8 $u / run 2 $u2 (mean ${CONC[$n]}) | $a | tools: $tl"
}
grep -q '"method":"dflash"' /etc/qwen4/prod.env || { log "prod.env is not a DFlash2 config - no A/B, production unchanged"; exit 1; }
gpu_free
variant radix-k3 $RADIX 3 || { log "reference run failed - production stays on RadixArk"; exit 1; }
variant own-k3 $NEW 3
variant own-k4 $NEW 4
variant own-k5 $NEW 5

# 7 decision: the drafter itself must be better at equal k (own-k3 acceptance >= +3%), then the fastest candidate
#   that keeps code >= -2%, copy >= -3% and 8 users >= -5% (mean of 2 runs) wins
WIN=""
better=$(awk -v a="${ACC[own-k3]:-}" -v ra="${ACC[radix-k3]:-}" 'BEGIN { exit !(a != "" && ra != "" && a >= 1.03 * ra) }' && echo y)
for n in own-k3 own-k4 own-k5; do
  [ "$better" = y ] && [ -n "${CODE[$n]:-}" ] && [ -n "${CODE[radix-k3]:-}" ] || continue
  awk -v c="${CODE[$n]}" -v rc="${CODE[radix-k3]}" -v p="${COPY[$n]:-0}" -v rp="${COPY[radix-k3]:-0}" \
      -v u="${CONC[$n]:-0}" -v ru="${CONC[radix-k3]:-0}" 'BEGIN { exit !(c >= 0.98 * rc && p >= 0.97 * rp && u >= 0.95 * ru) }' || continue
  if [ -z "$WIN" ] || awk "BEGIN{exit !(${CODE[$n]} > ${CODE[$WIN]})}"; then WIN=$n; fi
done
log "A/B: radix-k3 code ${CODE[radix-k3]:-?} copy ${COPY[radix-k3]:-?} u8 ${CONC[radix-k3]:-?} acc ${ACC[radix-k3]:-?} | own-k3 code ${CODE[own-k3]:-?} copy ${COPY[own-k3]:-?} u8 ${CONC[own-k3]:-?} acc ${ACC[own-k3]:-?} | own-k4 code ${CODE[own-k4]:-?} copy ${COPY[own-k4]:-?} u8 ${CONC[own-k4]:-?} acc ${ACC[own-k4]:-?} | own-k5 code ${CODE[own-k5]:-?} copy ${COPY[own-k5]:-?} u8 ${CONC[own-k5]:-?} acc ${ACC[own-k5]:-?} -> ${WIN:-no winner, production stays on RadixArk}"
[ -n "$WIN" ] || exit 0

cp -p /etc/qwen4/prod.env /etc/qwen4/prod-radix.env
cp -p /etc/qwen4/ab-$WIN.env /etc/qwen4/prod-own.env
cp -p /etc/qwen4/prod-own.env /etc/qwen4/prod.env
restart_to /etc/qwen4/prod.env || { log "$WIN as prod did not come up - back to RadixArk"; cp -p /etc/qwen4/prod-radix.env /etc/qwen4/prod.env; exit 1; }
cd /root/tune/q4
python3 agent_check.py 18020 5 4 > $T/cert-own-agent.txt 2>&1
R=$(python3 - $T/cert-own-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
keep = len(rows) >= 90 and ok >= 0.95 * len(rows) and caps <= 2 and not bad
print(f"{'KEEP' if keep else 'REJECT'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
cd $D
log "agent x5 on $WIN: $(grep TOTAL $T/cert-own-agent.txt) -> $R"
if [ "${R%% *}" = KEEP ]; then
  log "PRODUCTION -> own drafter $WIN (prod.env; RadixArk config kept as prod-radix.env)"
else
  cp -p /etc/qwen4/prod-radix.env /etc/qwen4/prod.env
  restart_to /etc/qwen4/prod.env && log "certification failed - back on RadixArk k=3"
fi
