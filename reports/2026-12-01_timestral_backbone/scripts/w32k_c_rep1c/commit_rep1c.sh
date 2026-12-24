#!/bin/bash
# cf#513, 2026-12-20 (run_w32k_c_rep1c_elisa_brief.md): commit_stop.sh of w32k_fb32 for the elisa run. In order: the copy of
# the tool scripts to scripts/w32k_c_rep1c/, the token scan, the rebase on the branch head (fetch, then rebase: no pull), the
# commit of results/<run> and scripts/w32k_c_rep1c with the message of the file <msg>, the STE lint of the changed files, the
# push. A stop record (record_rep1c.sh <k>) comes before, when the commit is that of a stop.
#   bash commit_rep1c.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_c_rep1c; R=$CF/runner/wt_sigrege01; P=reports/2026-12-01_timestral_backbone
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
mkdir -p "$R/$P/scripts/w32k_c_rep1c"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/w32k_c_rep1c/"
cp -p "$CF/elisa_train/$RUN/elisa_jobs.sh" "$R/$P/scripts/w32k_c_rep1c/elisa_jobs.sh"
cd "$R"
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "$P/results/$RUN" "$P/scripts/w32k_c_rep1c"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git fetch -q origin
git add "$P/results/$RUN" "$P/scripts/w32k_c_rep1c"
git commit -q -F "$MSG"
git rebase -q origin/feature/contrastive-forecasting-513-sigrege01
./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_rep1c.txt 2>&1 || { tail -n 8 /tmp/lint_rep1c.txt; echo "LINT FAIL: no push"; exit 2; }
git push -q origin HEAD:feature/contrastive-forecasting-513-sigrege01
git log --oneline -1 | cut -c1-120
