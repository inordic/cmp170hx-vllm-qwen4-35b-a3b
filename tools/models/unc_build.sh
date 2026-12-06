#!/bin/bash
set -e
cd /root/tune/q4
P=/opt/qwen4/venv/bin/python
$P build_unc.py edits
$P build_unc.py shards
$P build_unc.py assemble
echo "UNC BUILD DONE" >> /opt/qwen4/work/unc/build.log
