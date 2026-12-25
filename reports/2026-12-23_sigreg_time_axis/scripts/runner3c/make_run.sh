#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md): the run folder of run 3c, from the run folder of [S64] on cf-513ar (the part that wrote its
# 80k save: results/<S64>/run_folder_cf-513ar/ of cf#513 on origin/experiments), as make_run.sh of runs 1 to 3b (scripts/runner/,
# scripts/runner2/, scripts/runner3/, scripts/runner3b/).
#   - run.env: RUN and FLAGS of reports/2026-12-23_sigreg_time_axis/scripts/run3c.env of the PR, with --data-root /workspace/gift
#     at the place of the [S64] box FLAGS. The other lines: those of the [S64] box run.env, with the code c9239c99, no Hub token,
#     HF_HUB_OFFLINE=1, MAX_HEADS=2 (2 GPUs) and NUMPY_MADVISE_HUGEPAGE=0 (the stall fix of cf-513ar: no change of a value).
#   - score.env: that of [S64] with SCORE_CODE=/workspace/code_c9239c99 (against run 3b, 33e5df3d: train.py, the tests,
#     README.md and 2 files of the report folder change; score.py and train_head.py = those of 6d0067a1, run 1).
#   - run.sh, supervise.sh, stop_at.sh, oom_guard.sh, follow_heads.sh, score_one.sh: those of [S64], unchanged.
#   - jobs_box.sh and net_peers.py of this folder (the GPU queue of the brief, and the alarms).
# It prints the diff of run.env against the [S64] box run.env.
#   bash make_run.sh <worktree of the PR> <dest folder>
set -euo pipefail
WT=${1:?}; DEST=${2:?}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
SRC=reports/2026-12-01_timestral_backbone/results/$S64/run_folder_cf-513ar
PR_ENV=$WT/reports/2026-12-23_sigreg_time_axis/scripts/run3c.env
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
RUN=$(src "$PR_ENV" RUN); F=$(src "$PR_ENV" FLAGS)
[ -n "$RUN" ] && [[ "$F" == *" --run-name $RUN" ]] || { echo "the PR run.env: no RUN, or FLAGS do not end with --run-name RUN"; exit 2; }
[ "$(grep -o -F -- ' --schedule linear ' <<< " $F " | wc -l)" = 1 ] || { echo "the PR FLAGS: not one --schedule linear"; exit 2; }
F=${F/ --schedule linear / --schedule linear --data-root /workspace/gift }
D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
mkdir -p "$D"
T=$(mktemp -d)
git -C "$WT" show "origin/experiments:$SRC/run.env" > "$T/run.env"
git -C "$WT" show "origin/experiments:$SRC/score.env" > "$T/score.env"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh; do
  git -C "$WT" show "origin/experiments:$SRC/$f" > "$D/$f"
done
cp -p "$HERE/jobs_box.sh" "$HERE/net_peers.py" "$D/"
{
cat <<EOT
# cf#528 run 3c, 2026-12-25 (run_brief_r3c.md): run 3b with SIGReg of h along T and along B on sphere(h), the latent that the
# forecaster reads (--sigreg-h-sphere true), c = 0.72 (the default of --residual-variance), on cf-528d.
# FLAGS: reports/2026-12-23_sigreg_time_axis/scripts/run3c.env of the PR (commit c9239c99) with --data-root /workspace/gift (the
# local copy of GiftEvalPretrain, as the box part of [S64]). The other lines: the run.env of [S64] on cf-513ar
# ($SRC/run.env of cf#513), with the code c9239c99 for the trainer, the heads and the scores, no Hub token, HF_HUB_OFFLINE=1,
# MAX_HEADS=2 (2 GPUs) and NUMPY_MADVISE_HUGEPAGE=0 (only the memory advice of numpy: no value changes).
RUN=$RUN
FLAGS="$F"
EOT
grep -v '^#' "$T/run.env" | grep -v -E '^(RUN|FLAGS)=' \
  | sed -E -e 's#^CODE=/workspace/cf513/code_f2c21236$#CODE=/workspace/code_c9239c99#' \
           -e 's#^HEAD_CODE=/workspace/cf513/code_f2c21236$#HEAD_CODE=/workspace/code_c9239c99#' \
           -e 's#^HF_TOKEN_FILE=.*$#HF_TOKEN_FILE=#' \
           -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=2/'
echo 'export HF_HUB_OFFLINE=1'
echo 'export NUMPY_MADVISE_HUGEPAGE=0'
} > "$D/run.env"
{ grep '^#' "$T/score.env"; echo "# cf#528 run 3c: the score code of the run, c9239c99 (score.py = that of 6d0067a1, run 1)."
  grep -v '^#' "$T/score.env" | sed -E 's#^SCORE_CODE=/workspace/cf513/code_f2c21236$#SCORE_CODE=/workspace/code_c9239c99#'; } > "$D/score.env"
for want in 'CODE=/workspace/code_c9239c99' 'HEAD_CODE=/workspace/code_c9239c99' 'HF_TOKEN_FILE=' 'MAX_HEADS=2' 'TRAIN_LOOKAHEAD=' 'HEAD_LOOKAHEAD=' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'export HF_HUB_OFFLINE=1' 'export NUMPY_MADVISE_HUGEPAGE=0' 'STOP_K=${STOP_K:-80}' \
            'STOPS="${STOPS:-10 20 40 60 80}"' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"' \
            'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID'; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
grep -q -x -F 'SCORE_CODE=/workspace/code_c9239c99' "$D/score.env" || { echo "score.env: no SCORE_CODE"; exit 2; }
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env against the [S64] box run.env (no comment lines):"
diff <(grep -v '^#' "$T/run.env") <(grep -v '^#' "$D/run.env") || true
echo "== score.env against the [S64] box score.env (no comment lines):"
diff <(grep -v '^#' "$T/score.env") <(grep -v '^#' "$D/score.env") || true
rm -rf "$T"
echo "$RUN"
