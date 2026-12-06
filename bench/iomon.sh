#!/bin/bash
# log EngineCore read_bytes (disk) and page-cache size every 2 s
while true; do
  p=$(pgrep -f "EngineCore" | head -1)
  if [ -n "$p" ]; then
    rb=$(awk "/^read_bytes/ {print \$2}" /proc/$p/io 2>/dev/null)
    echo "$(date -u +%T) $p $rb $(awk "/^Cached:/ {print \$2}" /proc/meminfo)"
  fi
  sleep 2
done
