#!/bin/bash
# cf#513, 2026-12-23 (run_ablation_brief.md): the BUSY_INIT of a new start of the dispatcher of cf-513ba, from the GPU processes of
# the box (the idea of busy_now_ax.py of cf-513ax). For each GPU: train_head.py -> "<gpu>=head:<run>:<k>" (the save name
# <run>[_r<n>]_<k>k.pth in its arguments), score.py -> "<gpu>=score:<run>:<k>:<label>" (its folder eval/<k>k/<label>_<sha8>),
# train.py -> "<gpu>=trainer:<run>". A GPU with no process gives no entry. It prints one line (the BUSY_INIT value) and, on stderr,
# one line for each GPU.
#   BUSY_INIT="$(bash busy_now_ba.sh)"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
timeout 60 ssh -n $O -p 33045 root@76.71.90.228 'for g in 0 1 2 3 4 5 6 7; do p=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | head -n 1); [ -n "$p" ] || { echo "$g -"; continue; }; echo "$g $(readlink /proc/$p/cwd) $(tr "\0" " " < /proc/$p/cmdline)"; done' | python3 /home/jupyter/cf_runs/cf-513/runner/box_ba/busy_now_ba.py
