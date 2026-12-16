#!/bin/bash
# The SSH key of elisa on a rented box of cf#513. vast.ai can write /root/.ssh/authorized_keys of a box again with the
# keys of the account only (cf-513o, 2026-12-12 00:11:17 UTC). The box scripts of elisa (pull_box.sh, the waiters, the
# stop scripts) use the default key ~/.ssh/id_rsa. When that key fails, this script adds its public key again with the
# vastrun-kit key (with a newline first when the last line has none), and logs it. Exit code 0 when the default key
# works at the end.
#   BOX=root@<ip> PORT=<port> [LOG=<log>] bash key_heal.sh
BOX="${BOX:?}"; PORT="${PORT:?}"; LOG="${LOG:-/home/jupyter/cf_runs/cf-513/logs/key_heal.log}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
timeout 40 ssh -n -p "$PORT" $O "$BOX" true 2> /dev/null && exit 0
# 2026-12-16: ~/.ssh/id_rsa is gone from elisa (about 14:20 UTC), so the default key is ~/.ssh/id_ed25519.
PUB=~/.ssh/id_rsa.pub; [ -s "$PUB" ] || PUB=~/.ssh/id_ed25519.pub
timeout 40 ssh -i ~/.ssh/id_ed25519_vastai -o IdentitiesOnly=yes -p "$PORT" $O "$BOX" \
  'f=/root/.ssh/authorized_keys; [ -n "$(tail -c1 $f)" ] && echo >> $f; cat >> $f; chmod 600 $f' < "$PUB"
if timeout 40 ssh -n -p "$PORT" $O "$BOX" true 2> /dev/null; then
  echo "$(date -u +%FT%TZ) $BOX -p $PORT: the default key failed; its public key added again with the vastrun-kit key: works" >> "$LOG"; exit 0
fi
echo "$(date -u +%FT%TZ) $BOX -p $PORT: the default key failed, and the add with the vastrun-kit key did not fix it" >> "$LOG"; exit 1
