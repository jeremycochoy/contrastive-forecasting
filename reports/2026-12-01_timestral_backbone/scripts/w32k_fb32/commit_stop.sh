#!/bin/bash
# cf#513, 2026-12-18 (run_w32k_p32fb_brief.md): the records of one stop of the fb32 run on the branch. In order: record_fb32.sh
# <k>, the token scan, the merge of the branch head (fast-forward only), the commit with the message of the file <msg>, the STE
# lint of the changed files, the push. It prints the commit and the 3 rows of the stop.
#   bash commit_stop.sh <k> <file with the commit message>
set -euo pipefail
K=${1:?}; MSG=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_fb32; R=$CF/runner/wt_sigrege01; P=reports/2026-12-01_timestral_backbone
RUN=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k
bash "$W/record_fb32.sh" "$K"
cd "$R"
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "$P/results/$RUN" "$P/results/boxes_2026-12-18" "$P/scripts/w32k_fb32"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git fetch -q origin && git merge --ff-only origin/feature/contrastive-forecasting-513-sigrege01 | tail -n 1
git add "$P/results/$RUN" "$P/results/boxes_2026-12-18" "$P/scripts/w32k_fb32"
git commit -q -F "$MSG"
./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_fb32.txt 2>&1 || { tail -n 5 /tmp/lint_fb32.txt; echo "LINT FAIL: no push"; exit 2; }
git push -q origin HEAD:feature/contrastive-forecasting-513-sigrege01
git log --oneline -1 | cut -c1-120
grep -E ",$K,ts" "$P/results/$RUN/scores.csv" | cut -d, -f2-6
