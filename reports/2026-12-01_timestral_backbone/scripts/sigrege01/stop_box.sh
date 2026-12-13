#!/bin/bash
# The work of the runner at a stop K of a run of cf#513 at window 4,096 on its box (stop_resume.sh of the resumed DropKey
# run, with the run, its control, its box and its name in the stop table as variables):
#   1. one pull of the losses CSV, the box logs, results/, the eval folders and the heads (the rsync lines of
#      pull_box.sh), so that the stop needs no wait for the next poll of the puller;
#   2. collect.sh of the run (results/<run>/: scores.csv, stop_<K>k.md, loss_parts, logs_cf-513n/, elisa_logs/);
#   3. the stop files of the earlier stops go back to their committed text (a stop file records its stop);
#   4. cosines_<K>k.txt: the cosines of the steps (K - 5) x 1,000 + 1 to K x 1,000, for the run and its control;
#   5. the divergence test of the stop file, and alarm_divergence_<K>k.txt when the run diverges at K;
#   6. the S3 record of the stop: the backbone, its optimizer file and the head final.
#   RUN=<run> CTRL=<control run> BOX=root@<ip> PORT=<port> NAME="<the name of the run in stop_table.py>" bash stop_box.sh <K>
set -uo pipefail
K="${1:?}"
RUN="${RUN:?}"; CTRL="${CTRL:?}"; NAME="${NAME:?}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone
D=$EXP/results/$RUN; L=$CF/$RUN; H=/workspace/cf513
BOX="${BOX:?}"; PORT="${PORT:?}"
XS="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) stop ${K}k: $*"; }
timeout 1200 rsync -a --exclude='*.pth' -e "$XS" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null || log "pull of checkpoints failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null || log "pull of logs failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null || log "pull of results failed"
timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null || log "pull of eval failed"
timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed"
for c in b4 b4_c1024; do
  [ -s "$L/eval/${K}k/${c}_3ca9ebd8/gift_eval_results/summary.txt" ] || { log "ABORT: no $c summary of ${K}k on elisa"; exit 2; }
done
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 2
for f in "$D"/stop_*k.md; do
  [ "$(basename "$f")" = "stop_${K}k.md" ] && continue
  git -C "$W" cat-file -e "HEAD:${f#"$W"/}" 2> /dev/null && git -C "$W" checkout HEAD -- "${f#"$W"/}"
done
python3 "$EXP/scripts/sigrege01/cosine_window.py" $(( (K - 5) * 1000 + 1 )) $(( K * 1000 )) "$CF" "$RUN" "$CTRL" \
  > "$D/cosines_${K}k.txt"
line=$(grep -m1 -F -- "- $NAME:" "$D/stop_${K}k.md")
if grep -q -E " ${K}k: \+[0-9.]+ against [0-9]+k, diverges" <<< "$line"; then
  { echo "$(date -u +%FT%TZ) divergence test of the ${K}k stop of $RUN (the rule of the orchestrator: the full-context"
    echo "GM-MASE more than 0.0186 above the best earlier stop of the run): above the limit."
    echo "$line"
    echo "The run continues to 166k: the brief says to record the alarm and to message the orchestrator."; } \
    > "$D/alarm_divergence_${K}k.txt"
  log "DIVERGENCE: $D/alarm_divergence_${K}k.txt"
fi
cat "$D/stop_${K}k.md" "$D/cosines_${K}k.txt"
echo "S3 record of ${K}k:"
grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$L/s3_box_record.tsv" || echo "  (none yet)"
git -C "$W" status --short | grep -v '^??' ; git -C "$W" status --short | grep '^??'
