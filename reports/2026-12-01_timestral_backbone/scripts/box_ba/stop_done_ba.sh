#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the steps of the runner of cf-513ba at a STOP COMPLETE of a head that cf-513ba claimed:
# stop_commit_ba.sh <row or extra id> <k> f2c21236 (stop_<k>k.md, scores.csv, eval, head CSV, logs; commit and push), then one PR
# comment (the open PR of the branch, else #527, the order of the orchestrator of 22:5x UTC) with the table of stop_<k>k.md, then one line for the message to the orchestrator.
#   bash stop_done_ba.sh <run name> <k>
set -uo pipefail
RUN=${1:?}; K=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs; SHA=f2c21236
REPO=jeremycochoy/contrastive-forecasting; BR=feature/contrastive-forecasting-513-sigrege01
P=reports/2026-12-01_timestral_backbone/results
source "$W/lib_ba.sh"; ID=$(row_of "$RUN") || { echo "no row or extra id for $RUN"; exit 2; }
c=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"' _ "$CF/box_train/$RUN/score.env" 2> /dev/null); c=${c##*/code_}; SHA=${c:0:8}; SHA=${SHA:-f2c21236}   # v2: the score code of the run (row 10: df669ea0)
out=$(timeout 900 bash "$W/stop_commit_ba.sh" "$ID" "$K" "$SHA" 2>&1); rc=$?
echo "$out" | tail -n 4 | cut -c1-300
[ "$rc" = 0 ] || { echo "STOP_COMMIT FAIL rc $rc"; exit 2; }
commit=$(git -C "$CF/runner/wt_box_ba" log --oneline -1 | cut -d' ' -f1)
scores=$(grep -o 'SCORES .*' <<< "$out" | sed -E 's/^SCORES [^:]*: //')
md=$CF/runner/wt_box_ba/$P/$RUN/stop_${K}k.md
pr=$(gh pr list --repo "$REPO" --head "$BR" --state open --json number --jq '.[0].number' 2> /dev/null); pr=${pr:-527}
{ echo "«Agent ExperimentRunner claude-opus-5-5 writing»"; echo
  echo "**$(head -n 1 "$md" | sed -E 's/^\*\*([0-9]+k stop)\*\* of `[^`]*`: /\1, /; s/\. 97 configs.*//')** (head and scores on cf-513ba)."; echo
  sed -n '/^| Context | Row/,/^$/p' "$md"
  sed -n '/^| Context | Score | Row/,/^$/p' "$md" | awk -F'|' '/^[|]/ && NR > 2 && $7 !~ /within noise/ {n++} END {printf "Beyond the noise thresholds: %d of 6 values.\n", n + 0}'
  echo "Directory: \`$P/$RUN/stop_${K}k.md\` (commit $commit)."; } > "$L/pr_comment_${ID}_${K}k.md"
url=$(gh pr comment "$pr" --repo "$REPO" --body-file "$L/pr_comment_${ID}_${K}k.md" 2>&1 | tail -n 1)
echo "PR comment: $url"
echo "LINE: STOP COMPLETE row $ID ${K}k: $scores (GM-MASE/GM-CRPS at 32,768, 8,192, 1,024). $(sed -n '/^| Context | Score | Row/,/^$/p' "$md" | awk -F'|' '/^[|]/ && NR > 2 {gsub(/^ +| +$/, "", $7); v[$7]++} END {for (k in v) printf "%s %d, ", k, v[k]}' | sed 's/, $//'). Commit $commit, PR #$pr."
