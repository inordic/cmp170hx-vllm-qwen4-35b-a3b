#!/bin/bash
d=/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8
python3 /root/tune/q4/fetch.py Beling86/Qwen4-35B-A3B-W8A8-INT8 $d
cd /opt/qwen4/models && aria2c -i $d.aria2 -j 2 -x 16 -s 16 -k 16M --file-allocation=none --auto-file-renaming=false --allow-overwrite=true --continue=true --max-tries=50 --retry-wait=5 --summary-interval=0 --console-log-level=warn
echo "$(date -u +%T) w8a8 fetch rc=$?; $(python3 /root/tune/q4/fetch.py Beling86/Qwen4-35B-A3B-W8A8-INT8 $d)"
cd $d && sha256sum -c --quiet $d.sha256 > /root/tune/q4/sha-w8a8.log 2>&1; echo "$(date -u +%T) sha256 Qwen4-35B-A3B-W8A8-INT8: rc=$? $(grep -c FAILED /root/tune/q4/sha-w8a8.log) failed"
