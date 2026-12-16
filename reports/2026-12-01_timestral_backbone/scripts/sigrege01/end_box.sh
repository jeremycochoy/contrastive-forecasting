#!/bin/bash
# The end of a run of cf#513 at its newest save, on an order of the orchestrator (the procedure of the end of the
# DropKey 0.25 run on cf-513n, 2026-12-11):
#   1. stop_at.sh with STOP_K=K on the box: when the pair of step K loads, it writes the file stop (supervise.sh starts
#      no new trainer) and sends SIGTERM to the trainer;
#   2. one copy poll to S3 (s3_box_copy.py, the arguments of the puller), then the pair check of K from S3
#      (s3_pair_check.py: size, md5 = ETag, load, finite values, step) to results/<run>/s3_pair_check_<K>k.txt;
#   3. a last pull of the losses CSV, the box logs and results/, then the elisa puller of the run and the box loops stop
#      by PID;
#   4. the S3 complete check of the run (s3_complete_check.py) to results/<run>/s3_complete_check_<K>k.txt.
#   RUN=<run> BOX=root@<ip> PORT=<port> CODE=<code folder> [STEM=<file stem>] [KEEP=10,25,...] [NO_CLEANUP=1] bash end_box.sh <K>
# NO_CLEANUP=1: delete no optimizer file in S3. Step 1 does nothing when the trainer stopped at the save of K before.
set -uo pipefail
K="${1:?}"
RUN="${RUN:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; CODE="${CODE:?}"; STEM="${STEM:-$RUN}"
KEEP="${KEEP:-10,25,50,75,100,125,150,166}"
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; L=$CF/$RUN; H=/workspace/cf513
D=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results/$RUN
PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
XS="ssh -p $PORT $O"
log() { echo "$(date -u +%FT%TZ) end ${K}k: $*"; }
x() { timeout 120 ssh -n -p "$PORT" $O "$BOX" "$@"; }
# 1. the trainer stops right after the save of K (or at once, when that save exists)
STOPPED="grep -q 'stop_at: ${STEM}_${K}k.pth and its optimizer file load' $H/$RUN/logs/stop_at.log && ! pgrep -f -- '--run-name $RUN( |\$)' > /dev/null"
if x "$STOPPED"; then log "the trainer stopped before this script"; else
  x "cd $H/$RUN && echo \"\$(date -u +%FT%TZ) runner: stop_at.sh with STOP_K=$K (the order of the orchestrator: the run ends at its newest save)\" >> logs/stop_at.log && STOP_K=$K setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
fi
until x "grep -q 'stop_at: ${STEM}_${K}k.pth and its optimizer file load' $H/$RUN/logs/stop_at.log && ! pgrep -f -- '--run-name $RUN( |\$)' > /dev/null"; do sleep 20; done
log "the trainer stopped: $(x "grep 'stop_at: ${STEM}_${K}k.pth' $H/$RUN/logs/stop_at.log | tail -n 1")"
# a score of a stop that still runs ends first (the score loop writes its results file at the end of the score)
until ! x "pgrep -f 'python3 .*/[s]core[.]py ' > /dev/null"; do sleep 30; done
log "no score runs on the box"
# 2. the pair in S3, then its check
timeout 3600 "$PY" "$T/s3_box_copy.py" copy "$RUN" "$BOX" "$PORT" --stops "$(seq -s ' ' 5 5 "$K")" --box-h "$H" \
  --record "$L/s3_box_record.tsv" --card cf-513 --keep-optimizer "$KEEP" --every-save --folder checkpoints --heads ${NO_CLEANUP:+--no-cleanup}
(cd "$CF" && timeout 1200 /usr/bin/python3 "$T/s3_pair_check.py" "$RUN" "$K" "$CODE" "$STEM") | tee "$D/s3_pair_check_${K}k.txt"
# 3. a last pull, then the puller and the box loops stop by PID
timeout 1200 rsync -a --exclude='*.pth' -e "$XS" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null && log "losses CSV pulled"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null && log "box logs pulled"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null
for p in $(pgrep -f 'pull_box[.]sh'); do
  [ "$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep '^RUN=' | cut -d= -f2)" = "$RUN" ] || continue
  kill "$p" && log "puller stopped by PID $p" | tee -a "$CF/logs/pull_$RUN.log"
done
x "cd $H/$RUN; for p in \$(pgrep -f '^bash (stop_at|follow_heads|score_loop|supervise)[.]sh'); do a=\$(ps -o args= -p \$p); kill \$p && echo \"\$(date -u +%FT%TZ) runner: \$a (PID \$p) stopped (the run ended at its ${K}k save)\"; done | tee -a logs/end_of_run.log; sleep 2; echo \"left: \$(ps -eo args | grep -c -E '^(python3|bash (supervise|stop_at|follow_heads|score_loop)[.]sh)') python and loop processes; GPU \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)\""
# 4. the S3 complete check
{ echo "$(date -u +%FT%TZ) S3 complete check of $RUN after its end at the ${K}k save"
  (cd "$CF" && timeout 1800 "$PY" "$T/s3_complete_check.py" "$RUN" "$BOX" "$PORT" --stops "$(seq -s ' ' 5 5 "$K")" \
    --keep-optimizer "$KEEP" 2>&1); echo "rc $?"; } | tee "$D/s3_complete_check_${K}k.txt"
