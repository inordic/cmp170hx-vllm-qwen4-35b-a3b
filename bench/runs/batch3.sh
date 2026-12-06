#!/bin/bash
/root/tune/q4/ctx.sh v16-1m-fp8kv v16-1m-fp8kv 250000,500000,900000
/root/tune/q4/ctx.sh v17-512k-bf16kv v17-512k-bf16kv 250000,500000
echo "BATCH3 DONE" >> /root/tune/q4/SUMMARY.md
