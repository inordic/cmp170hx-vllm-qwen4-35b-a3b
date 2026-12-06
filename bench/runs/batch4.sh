#!/bin/bash
while systemctl is-active -q q4-batch3; do sleep 15; done
/root/tune/q4/vis.sh v18-1m-vision v18-1m-vision
/root/tune/q4/vis.sh v19-fp8-official v19-fp8-official
echo "BATCH4 DONE" >> /root/tune/q4/SUMMARY.md
