#!/bin/bash
# cf#513, 2026-12-22: stop_commit_ax.sh of box_ax (runner [17c306]) for cf-513ba: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): stop_commit_aw.sh of box_aw for cf-513ba: the records of one stop of a row on the branch.
# In order: record_ba.sh <row> <k> <sha8>, a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and
# 1,024), commit_ba.sh. It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_ba.sh <row> <k> <sha8 of the score code>
set -euo pipefail
ROW=${1:?}; K=${2:?}; SHA=${3:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba
source "$W/lib_ba.sh"; RUN=$(run_of "$ROW") || { echo "unknown row $ROW"; exit 2; }
line=$(grep -v '^#' "$ROWS_TSV" | awk -F'\t' -v r="$ROW" '$1 == r')
if [ -n "$line" ]; then IFS=$'\t' read -r _ SUF REFN CHANGE <<< "$line"; WHAT="ablation row $ROW ($SUF, ${CHANGE/ -rep-positive/, no --rep-positive})"
else line=$(grep -v '^#' "$EXTRA_TSV" | awk -F'\t' -v r="$ROW" '$1 == r'); IFS=$'\t' read -r _ _ REFN _ CHANGE _ <<< "$line"; WHAT="[$ROW] ($CHANGE)"; fi
[ "$REFN" = EL ] && REF="[E+Lrep]" || REF="blue with the sphere"
# 21:3x UTC: other boxes write records into the same run folders (scores.csv): start from the newest branch head (the worktree is a
# detached HEAD with no change after each push), so the rebase of commit_ba.sh finds no stale file.
WT=$CF/runner/wt_box_ba; BR=feature/contrastive-forecasting-513-sigrege01
[ -z "$(git -C "$WT" status --porcelain)" ] || { echo "the worktree $WT has changes: no update, no record"; exit 2; }
git -C "$WT" fetch -q origin && git -C "$WT" checkout -q --detach "origin/$BR" || { echo "no fetch or checkout of origin/$BR"; exit 2; }
bash "$W/record_ba.sh" "$ROW" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
scores="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513ba: the ${K}k stop of $WHAT. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $scores. The head on cf-513ba (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with $REF (#513)" > "$msg"
bash "$W/commit_ba.sh" "$msg"
rm -f "$msg"
echo "SCORES row $ROW ${K}k (32,768, 8,192, 1,024): $scores"
