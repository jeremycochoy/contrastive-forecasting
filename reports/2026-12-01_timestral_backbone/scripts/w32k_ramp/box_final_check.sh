#!/bin/bash
# cf#513, 2026-12-16: box_final_check.sh of scratch_b256 for cf-513am (the archive folder box_archive/<label>_2026-12-17/,
# the head and eval helpers of scratch_b256). The text of box_final_check.sh: the final check of a head box before its destroy (the rule of the orchestrator: "When a box has no job
# left and its files are on elisa and in S3, tell me"). In order:
#   1. no head and no score on the box; the score loops of the box stop (score_stop);
#   2. for each run and its stops of the box: s3_heads_check.py (the head final and its optimizer file in S3 with the bytes
#      of the box, the elisa copy of the head final with the same md5), eval_to_s3.py (the eval folders of each stop from
#      elisa to S3), s3_complete_check.py (the save pairs of the box in S3);
#   3. all files that are not .pth or .pt to $CF/box_archive/<label>_2026-12-16/ on elisa;
#   4. with TOKENS=delete: our Hub token files of the box go (a lent box).
#   [TOKENS=delete] bash box_final_check.sh <label> <root@ip> <port> <run>:<k>,<k>,... [<run>:<k>,...] > logs/<label>_final_check.log 2>&1
set -uo pipefail
LABEL=$1; BOX=$2; PORT=$3; shift 3
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; PY=/home/jupyter/rnd/.venv/bin/python3; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) final $LABEL: $*"; }
# Our jobs only: their command line names /workspace/cf513 (a lent box runs the jobs of another session elsewhere).
jobs=$(timeout 60 ssh -n $O -p "$PORT" "$BOX" "pgrep -c -f 'python3 .*/([t]rain_head|[s]core|[t]rain)[.]py .*/workspace/cf513/' || true")
[ "$jobs" = 0 ] || { log "ABORT: $jobs of our GPU jobs run on the box"; exit 2; }
timeout 60 ssh -n $O -p "$PORT" "$BOX" "for d in /workspace/cf513/timestral_*; do touch \$d/score_stop; done; for p in \$(pgrep -f '^bash [s]core_loop'); do case \$(readlink /proc/\$p/cwd) in /workspace/cf513/*) kill \$p;; esac; done; n=0; for p in \$(pgrep -f '^bash ([s]core_loop|[f]ollow_heads)'); do case \$(readlink /proc/\$p/cwd) in /workspace/cf513/*) n=\$((n + 1));; esac; done; echo \"our score loops and head followers left: \$n\"" | sed "s/^/$(date -u +%FT%TZ) final $LABEL: /"
for item in "$@"; do
  run=${item%%:*}; stops=$(tr ',' ' ' <<< "${item#*:}")
  log "== $run: stops $stops"
  timeout 900 "$PY" "$W/s3_heads_check.py" "$run" "$BOX" "$PORT" "$stops" 2>&1 | tail -n 1
  for k in $stops; do timeout 900 "$PY" "$W/eval_to_s3.py" "$run" "$k" 2>&1 | tail -n 1; done
  timeout 1800 "$PY" "$S/s3_complete_check.py" "$run" "$BOX" "$PORT" --stops "$stops" --keep-optimizer "$stops" 2>&1 | grep -E "NOT|COMPLETE" | cut -c1-200
done
A=$CF/box_archive/${LABEL}_${DAY:-2026-12-17}; mkdir -p "$A"
timeout 300 rsync -a -e "ssh -p $PORT $O" "$BOX:/workspace/logs/copy_gift.log" "$A/" < /dev/null && log "pull of /workspace/logs/copy_gift.log"
for d in cf513 stage2_check; do
  timeout 900 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='*.part' --exclude='__pycache__' --exclude='code_*/' \
    --exclude='gift_pretrain_index.json.gz' -e "ssh -p $PORT $O" "$BOX:/workspace/$d/" "$A/$d/" < /dev/null && log "pull of /workspace/$d: $(find "$A/$d" -type f | wc -l) files"
done
# TOKENS=delete (a lent box, the order of the orchestrator of about 16:50 UTC): our Hub token files go.
if [ "${TOKENS:-}" = delete ]; then
  timeout 60 ssh -n $O -p "$PORT" "$BOX" "rm -f /root/.cf513_hf_token /root/.cf513_hf_token2; ls /root/.cf513_hf_token* 2> /dev/null | wc -l" \
    | sed "s/^/$(date -u +%FT%TZ) final $LABEL: our token files deleted, left: /"
fi
log "end"
