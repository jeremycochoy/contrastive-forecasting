#!/bin/bash
# cf#513, 2026-12-25: the free disk of the head box cf-513bl (19 GB in all) each 5 min, in logs/disk_bl.log. An event under 1 GB free (then
# under 0.5 GB): a full disk stops a head. The file STOP_WATCH ends it.
#   setsid -f nohup bash disk_bl_watch.sh >> logs/disk_bl_watch.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; next=1024
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
while [ ! -e "$W/STOP_WATCH" ]; do
  free=$(timeout 60 ssh -n $O -p 40087 root@131.226.219.15 "df -BM --output=avail / | tail -n 1 | tr -dc 0-9")
  echo "$(date -u +%FT%TZ) ${free:-?} MB free" >> "$L/disk_bl.log"
  if [ -n "$free" ] && [ "$free" -lt "$next" ] 2> /dev/null; then
    echo "$(date -u +%FT%TZ) DISK UNDER $next MB on cf-513bl: $free MB free" >> "$L/events.log"; next=$(( next / 2 ))
  fi
  sleep 300
done
