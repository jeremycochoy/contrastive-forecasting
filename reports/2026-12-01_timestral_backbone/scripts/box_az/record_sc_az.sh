#!/bin/bash
# cf#513, 2026-12-23: record_sc_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-23: the records of one stop of a small blue model ([SC64] or [SC128b], trained on cf-513aw) that cf-513az scored (the
# shared queue; the orchestrator, 00:25 UTC: "the user wants their points on the scaling plots"). The stop table of the owner:
# aw_stop_table.py of box_aw (against [S64] or [S128], the same size with L_align, and blue with the sphere at width 256), with one more
# line: the head and the 3 scores of this stop ran on cf-513az. The rest as record_az.sh and stop_commit_az.sh: the worktree from
# origin/<branch>, scores.csv, the eval folders, the head losses CSV (gzip), the box logs, the commit (commit_az.sh), and the line of the
# 3 scores.
#   bash record_sc_az.sh <sc64|sc128b> <k> <sha8 of the score code>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; SHA=${3:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; LABELS="ts ts_c8192 ts_c1024"; LAB=cf-513az
case $WHICH in
  sc64) RUN=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[SC64] (blue with the sphere at width 64, 3 + 3 layers)" ;;
  sc128b) RUN=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[SC128b] (blue with the sphere at width 128, 3 + 3 layers)" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
WT=$CF/runner/wt_box_az; BR=feature/contrastive-forecasting-513-sigrege01
[ -z "$(git -C "$WT" status --porcelain)" ] || { echo "the worktree $WT has changes: no update, no record"; exit 2; }
git -C "$WT" fetch -q origin && git -C "$WT" checkout -q --detach "origin/$BR" || { echo "no fetch or checkout of origin/$BR"; exit 2; }
E=$WT/reports/2026-12-01_timestral_backbone/results; R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$CF/runner/box_aw/aw_stop_table.py" "$WHICH" "$K" "$SHA" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
printf '\n%s\n' "The head (train_head.py of $SHA, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513az (the shared queue of the ablation boxes), not on cf-513aw." >> "$R/stop_${K}k.md"
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
L=$CF/$RUN/logs_box_${LAB}_${K}k; D=$R/logs_${LAB}_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" follow_heads.log score_loop.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
[ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
cp -p "$W"/logs/pull_head_${RUN}_${K}k.log "$W"/logs/pull_head_${RUN}_${K}k_head.log "$D/" 2> /dev/null || true
vals=()
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  vals+=("$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}')/$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')")
done
scores="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513az: the ${K}k stop of $NAME (head and scores on cf-513az, the shared queue). GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $scores. stop_${K}k.md: the stop table of the owner cf-513aw (against [S64] or [S128] and blue with the sphere) (#513)" > "$msg"
bash "$W/commit_az.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $scores"
