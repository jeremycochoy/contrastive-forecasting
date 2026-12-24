#!/bin/bash
# The work of the runner at a stop K of the resumed timestral_w4096_align_cov_rep1c on cf-513r (cf#513,
# run_align_cov_resume_brief.md), as at its 75k stop:
#   1. wait for the 3 scores of K (full context, --context 1024, multivariate) on the box, then one pull of the losses
#      CSV, the box logs, results/, the eval folders and the heads;
#   2. collect.sh of the run (the box logs go to logs_cf-513r/), and stop_<K>k.md: stop_table.py, then stop_refs.py
#      (our best Timestral-5M training and each window 4,096 run with a score at K);
#   3. mv_vs_univariate_<K>k.txt (mv_vs_univariate.py); the files of the earlier stops go back to their committed text;
#   4. the divergence alarm file, when the run diverges at K; the S3 record of K.
#   BOX=root@<ip> PORT=<port> bash stop_align_cov.sh <K>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"
RUN=timestral_w4096_align_cov_rep1c; CODE=8b6a790b
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone
D=$EXP/results/$RUN; L=$CF/$RUN; H=/workspace/cf513; S=$EXP/scripts/sigrege01
NAME="L_align with covariates, L_rep weight 1 with a constant positive"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
XS="ssh -p $PORT $O"
log() { echo "$(date -u +%FT%TZ) stop ${K}k: $*"; }
for c in b4 b4_c1024 b4_mv; do
  until timeout 60 ssh -n -p "$PORT" $O "$BOX" "[ -s $H/$RUN/eval/${K}k/${c}_$CODE/gift_eval_results/summary.txt ]"; do sleep 60; done
done
log "the 3 scores are done on the box"
timeout 1200 rsync -a --exclude='*.pth' -e "$XS" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null || log "pull of checkpoints failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null || log "pull of logs failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null || log "pull of results failed"
timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null || log "pull of eval failed"
timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed"
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 1
{ echo ""; python3 "$S/stop_refs.py" "$K" --run "$RUN"; } >> "$D/stop_${K}k.md"
python3 "$S/mv_vs_univariate.py" "$D" "$K" "$CODE" > "$D/mv_vs_univariate_${K}k.txt" || log "mv_vs_univariate.py failed"
for f in "$D"/stop_*k.md "$D"/mv_vs_univariate_*k.txt; do
  case "$(basename "$f")" in "stop_${K}k.md" | "mv_vs_univariate_${K}k.txt") continue ;; esac
  git -C "$W" cat-file -e "HEAD:${f#"$W"/}" 2> /dev/null && git -C "$W" checkout HEAD -- "${f#"$W"/}"
done
line=$(grep -m1 -F -- "- $NAME:" "$D/stop_${K}k.md")
if grep -q -E " ${K}k: \+[0-9.]+ against [0-9]+k, diverges" <<< "$line"; then
  { echo "$(date -u +%FT%TZ) divergence test of the ${K}k stop of $RUN (the rule of the orchestrator: the full-context"
    echo "GM-MASE more than 0.0186 above the best earlier stop of the run): above the limit."; echo "$line"; } > "$D/alarm_divergence_${K}k.txt"
  log "DIVERGENCE: $D/alarm_divergence_${K}k.txt"
fi
cat "$D/stop_${K}k.md"; head -n 8 "$D/mv_vs_univariate_${K}k.txt"
echo "S3 record of ${K}k:"
grep -E "/(${RUN}_r2_${K}k(_optimizer)?\.pth|${RUN}_r2_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$L/s3_box_record.tsv" || echo "  (none yet)"
git -C "$W" status --short | head -n 40
