#!/bin/bash
# venv_next.sh - newest vLLM nightly in /opt/qwen4/venv-next (prod venv untouched), then check whether the sm80 patch applies
S=/root/tune/q4/SUMMARY.md; UV=/opt/qwen4/tools/bin/uv; V=/opt/qwen4/venv-next; L=/root/tune/q4/r/venv-next.log
log() { echo "- $(date -u +%T) [venv-next] $*" >> $S; }
log "start: newest vLLM nightly into $V"
{ $UV venv -p 3.12 $V && . $V/bin/activate && $UV pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match; } > $L 2>&1 || { log "install FAILED: $(tail -3 $L | tr "\n" " " | cut -c1-300)"; exit 1; }
ver=$($V/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)" 2>&1 | tail -1)
log "installed: $ver ($(du -sh $V | cut -f1))"
SP=$V/lib/python3.12/site-packages
if patch --dry-run -p1 -d $SP < /root/tune/q4/sm80.diff > /root/tune/q4/r/venv-next-patch.txt 2>&1; then
  patch -p1 -d $SP < /root/tune/q4/sm80.diff >> /root/tune/q4/r/venv-next-patch.txt 2>&1 && log "sm80 patch applied cleanly: $(grep -c "^patching" /root/tune/q4/r/venv-next-patch.txt) files; fuzz/offset: $(grep -c -E "fuzz|offset" /root/tune/q4/r/venv-next-patch.txt)"
else
  log "sm80 patch does NOT apply: $(grep -E "FAILED|can.t find|Reversed" /root/tune/q4/r/venv-next-patch.txt | tr "\n" " " | cut -c1-400)"
fi
log "VENV-NEXT DONE"
