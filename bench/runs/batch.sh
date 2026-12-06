#!/bin/bash
# batch.sh NAME:ENV[:MODE] ... - run rounds one after another
for spec in "$@"; do IFS=: read -r n e m <<< "$spec"; REUSE=1 /root/tune/q4/round.sh $n /etc/qwen4/$e.env ${m:-quick}; done
echo "BATCH DONE $*" >> /root/tune/q4/SUMMARY.md
