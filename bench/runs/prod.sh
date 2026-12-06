#!/bin/bash
# prod.sh - switch the server to Qwen4 production: final.env on 0.0.0.0:18020, enabled at boot with warm-up,
# console UI + request tailer pointed at the new model/log. Idempotent.
set -u
S=/root/tune/q4/SUMMARY.md; log() { echo "- $(date -u +%T) [prod] $*" | tee -a $S; }
cd /etc/qwen4
sed "s/^HOST=.*/HOST=0.0.0.0/" final.env > prod.env
log "prod.env: $(tr "\n" " " < prod.env)"
systemctl stop qwen4-server
for i in $(seq 60); do ss -ltn | grep -q ":18020 " || break; sleep 2; done
# logs: keep the tuning log; the request tailer reads /var/log/qwen-server.log, so point that path at the new log
[ -f /var/log/qwen4-server.log ] && mv /var/log/qwen4-server.log /root/tune/q4/qwen4-server-tuning.log
[ -f /var/log/qwen-server.log ] && [ ! -L /var/log/qwen-server.log ] && mv /var/log/qwen-server.log /var/log/qwen-server.log.old
touch /var/log/qwen4-server.log; ln -sfn /var/log/qwen4-server.log /var/log/qwen-server.log
ln -sfn /etc/qwen4/prod.env /etc/qwen4/active.env
systemctl daemon-reload
systemctl enable qwen4-server.service qwen4-warmup.service 2>&1 | tail -2
systemctl start qwen4-server.service
t0=$(date +%s)
until curl -sf -o /dev/null http://127.0.0.1:18020/health; do sleep 5; [ $(( $(date +%s) - t0 )) -gt 2400 ] && { log "server not healthy after 40 min"; exit 2; }; done
log "server healthy after $(( $(date +%s) - t0 )) s"
until grep -q "warmup done" /var/log/qwen4-warmup.log 2>/dev/null; do sleep 5; [ $(( $(date +%s) - t0 )) -gt 3000 ] && break; done
log "warm-up: $(grep "warmup done\|ERROR" /var/log/qwen4-warmup.log | tail -2 | tr "\n" " ")"
# console UI: new model id, context, and the GPU bus id this container actually has
UI=/etc/strata-vllm-ui/config
[ -f $UI.bak ] || cp -p $UI $UI.bak
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
sed -i -e "s/^VLLM_MODEL=.*/VLLM_MODEL=qwen4-35b-a3b/" -e "s/^VLLM_MAX_CONTEXT=.*/VLLM_MAX_CONTEXT=1048576/" -e "s/^GPU_PCI=.*/GPU_PCI=$PCI/" $UI
systemctl restart strata-vllm-ui vllm-request-tailer
systemctl stop q4-iomon 2>/dev/null
sleep 5
log "units: server $(systemctl is-enabled qwen4-server)/$(systemctl is-active qwen4-server), warmup $(systemctl is-enabled qwen4-warmup), ui $(systemctl is-active strata-vllm-ui), tailer $(systemctl is-active vllm-request-tailer)"
log "listen: $(ss -ltnp | grep -E ":18020 |:8088 " | awk "{print \$4}" | tr "\n" " ")"
log "models on <server-ip>: $(curl -s http://127.0.0.1:18020/v1/models | grep -o '"id":"[^"]*"' | tr "\n" " ")"
echo "PROD DONE" >> $S
