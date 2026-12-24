#!/bin/bash
# Waits (on elisa) for a line of the switch log of a box that matches $4, then prints the log. cf#513 round 5.
#   bash wait_switch.sh <port> <root@ip> <run> <regex> [max seconds]
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
P=$1; BX=$2; RUN=$3; RE=$4; MAX=${5:-7200}
end=$(( $(date +%s) + MAX ))
while [ "$(date +%s)" -lt "$end" ]; do
  out=$(timeout 60 ssh -n -p "$P" $O "$BX" "cat /workspace/cf513/$RUN/logs/switch.log" 2> /dev/null)
  if echo "$out" | grep -q -E "$RE"; then echo "$out"; exit 0; fi
  sleep 30
done
echo "timeout"; echo "$out"; exit 1
