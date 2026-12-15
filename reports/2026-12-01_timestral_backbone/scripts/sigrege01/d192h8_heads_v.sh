#!/bin/bash
# cf#513, 2026-12-15: the heads of the d192h8 run go to cf-513v (vast 65868624). The order of the orchestrator, 12:03 UTC:
# "from now, the heads of this run go to cf-513v, and the trainer keeps cf-513ah alone after the cs head ends".
# For each stop of STOPS:
#   1. wait for the whole pair of the save in S3 (the elisa puller of the trainer of cf-513ah copies it there);
#   2. put the pair in checkpoints/ of the run on cf-513v (seed_save_to_head_box.py: the backbone, then the optimizer file);
#      follow_heads.sh and score_loop.sh of cf-513v train the head (D2Z 15k, code 04a7ce72) and score it;
#   3. start the elisa puller of the head and the scores (pull_head_box.sh <k>, LABEL cf-513v, SHA 04a7ce72).
# The file stop_d192h8_heads_v in this folder ends the loop before the next stop.
#   setsid -f nohup bash d192h8_heads_v.sh >> $CF/rep0_scratch/logs/d192h8_heads_v.log 2>&1 < /dev/null
set -uo pipefail
RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; CF=/home/jupyter/cf_runs/cf-513; PY=/home/jupyter/rnd/.venv/bin/python3
V=root@180.189.55.43; VP=27377; STOPS="${STOPS:-20 40 60 80}"; L=$CF/rep0_scratch/logs; HERE=$CF/runner
log() { echo "$(date -u +%FT%TZ) heads_v: $*"; }
log "start: $RUN, stops $STOPS, head box cf-513v"
for k in $STOPS; do
  [ -e "$HERE/stop_d192h8_heads_v" ] && { log "the stop file: end"; exit 0; }
  log "${k}k: wait for the pair in S3"
  until timeout 21600 "$PY" "$HERE/seed_save_to_head_box.py" "$RUN" "$V" "$VP" "$k" --wait; do
    log "${k}k: the seed failed: one more try in 5 min"; sleep 300
  done
  (cd "$HERE" && BOX=$V PORT=$VP RUN=$RUN LABEL=cf-513v SHA=04a7ce72 setsid -f nohup bash pull_head_box.sh "$k" \
    >> "$L/pull_${k}k_cf-513v.log" 2>&1 < /dev/null)
  log "${k}k: the pair on cf-513v; the elisa puller started (log $L/pull_${k}k_cf-513v.log)"
done
log "end: all stops"
