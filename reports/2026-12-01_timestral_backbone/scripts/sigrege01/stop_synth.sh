#!/bin/bash
# The work of the runner at a stop K of timestral_w8192_align_rep1c_synth on cf-513q (cf#513, run_synth_only_brief.md):
#   1. one pull of the losses CSV, the box logs, results/, the eval folders and the heads (the rsync lines of
#      pull_box.sh);
#   2. collect.sh of the run (results/<run>/: run.env, score.env, logs/, elisa_logs/, scores.csv, the losses CSV);
#   3. stop_<K>k.md (synth_stop_table.py: the scores at 8,192 and 1,024, the Timestral run synthetic8h_const, the
#      curve and the divergence test); the stop files of the earlier stops go back to their committed text;
#   4. the S3 record of the stop: the backbone, its optimizer file and the head final.
#   bash stop_synth.sh <K>
set -uo pipefail
K="${1:?}"
RUN=timestral_w8192_align_rep1c_synth
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone
D=$EXP/results/$RUN; L=$CF/$RUN; H=/workspace/cf513
BOX=root@179.236.226.178; PORT=34569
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
  [ -s "$L/eval/${K}k/${c}_5642826f/gift_eval_results/summary.txt" ] || { log "ABORT: no $c summary of ${K}k on elisa"; exit 2; }
done
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 2
python3 "$EXP/scripts/sigrege01/synth_stop_table.py" "$K" > "$D/stop_${K}k.md"
for f in "$D"/stop_*k.md; do
  [ "$(basename "$f")" = "stop_${K}k.md" ] && continue
  git -C "$W" cat-file -e "HEAD:${f#"$W"/}" 2> /dev/null && git -C "$W" checkout HEAD -- "${f#"$W"/}"
done
cat "$D/stop_${K}k.md"
echo "S3 record of ${K}k:"
grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$L/s3_box_record.tsv" || echo "  (none yet)"
git -C "$W" status --short | grep -v '^??' ; git -C "$W" status --short | grep '^??'
