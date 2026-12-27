#!/bin/bash
# cf#528 4 runs (run_brief_4runs.md): the run folders of the 4 runs on cf-528e, as make_run.sh of runs 1 to 3c (scripts/runner*/).
# The 6 scripts of each folder (run.sh, supervise.sh, stop_at.sh, oom_guard.sh, follow_heads.sh, score_one.sh) are those of
# [S64] on cf-513ar (results/<S64>/run_folder_cf-513ar/ of cf#513 on origin/experiments), unchanged, as in runs 1 to 3c, with
# net_peers.py of run 3c. No jobs_box.sh: jobs4.py of this folder is the queue of the 4 GPUs.
#   3sphere: run 3b of cf#528, resumed from its 50k save to 80k. run.env = the run.env of run 3b on cf-528d
#            (box_run/<run 3b>/run.env: code 33e5df3d, the FLAGS of run3b.env), with STOPS 60 80 and MAX_HEADS=4.
#   lrep:    [S64+Lrep] of cf#513. The FLAGS of [S64] (s64_ref/run_cf-513ar.env) with --rep-weight 1 --rep-positive constant
#            in place of --rep-weight 0, and its run name. Code 4f5f4dc7. STOPS 10 20 40 80.
#   mup:     [S64-muP-1.45M] of cf#513. The FLAGS of [S64] with --width 128 (--heads 4) and --mup true --mup-base-width 64
#            --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1, and its run name. Code 4f5f4dc7. STOPS 10 20 40 80.
#            The other lines of lrep and mup: those of the [S64] box run.env, with the code 4f5f4dc7 for the trainer, the heads
#            and the scores, no Hub token, HF_HUB_OFFLINE=1, MAX_HEADS=4 and NUMPY_MADVISE_HUGEPAGE=0 (as runs 3b and 3c).
#   3clean:  run 3d of cf#528. RUN and FLAGS of reports/2026-12-23_sigreg_time_axis/scripts/run3clean.env of <commit> with
#            --data-root /workspace/gift, the other lines those of run 3b with the code <commit>. STOPS 10 20 40 60 80.
# score.env: that of [S64] with SCORE_CODE = the code of the run (as runs 3b and 3c).
# It prints the diff of run.env against its reference (run 3b, or the [S64] box run.env).
#   bash make_run4.sh <tag: 3sphere|lrep|mup|3clean> <dest folder> [<commit of 3clean>]
set -euo pipefail
TAG=${1:?}; DEST=${2:?}; COMMIT=${3:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT=/tmp/contrastive-forecasting-528
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
SRC=reports/2026-12-01_timestral_backbone/results/$S64/run_folder_cf-513ar
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
R3B_ENV=/home/jupyter/cf_runs/cf-528/box_run/$R3B/run.env
S64_ENV=/home/jupyter/cf_runs/cf-528/s64_ref/run_cf-513ar.env
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
# one replacement of $2 by $3 in the FLAGS $1, or an error
rep1() { [ "$(grep -o -F -- " $2 " <<< " $1 " | wc -l)" = 1 ] || { echo "FLAGS: not one '$2'" >&2; exit 2; }; local s=" $1 "; s=${s/ $2 / $3 }; s=${s# }; printf %s "${s% }"; }
T=$(mktemp -d)
git -C "$WT" show "origin/experiments:$SRC/score.env" > "$T/score.env"
case $TAG in
  3sphere)
    RUN=$R3B; REF=$R3B_ENV; CODE=/workspace/code_33e5df3d; STOPS="60 80"
    WHAT="# cf#528 3Sphere, 2026-12-25 (run_brief_4runs.md): run 3b (the residual on the sphere, code 33e5df3d), resumed from its 50k
# save and its optimizer file to 80k on cf-528e. No restart from zero: supervise.sh finds the 50k pair in checkpoints/ and
# starts run.sh with --resume <50k save>; the trainer then writes <run>_r2_* (train.py run_name). The lines: the run.env of run
# 3b on cf-528d (box_run/<run 3b>/run.env), with STOPS 60 80 (the stops of the brief) and MAX_HEADS=4 (4 GPUs)."
    BODY=$(grep -v '^#' "$REF" | sed -E -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=4/' -e 's/^STOPS=.*$/STOPS="${STOPS:-60 80}"/') ;;
  lrep|mup)
    REF=$S64_ENV; CODE=/workspace/code_4f5f4dc7; STOPS="10 20 40 80"
    F=$(src "$S64_ENV" FLAGS); old=$(src "$S64_ENV" RUN)
    if [ "$TAG" = lrep ]; then
      RUN=timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
      F=$(rep1 "$F" "--rep-weight 0" "--rep-weight 1 --rep-positive constant")
      WHAT="# cf#513 [S64+Lrep], 2026-12-25 (run_brief_4runs.md of the cf#528 orchestrator, the go of the cf#513 orchestrator): the
# FLAGS of [S64] (s64_ref/run_cf-513ar.env) with --rep-weight 1 --rep-positive constant in place of --rep-weight 0, on cf-528e."
    else
      RUN=timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k
      F=$(rep1 "$F" "--width 64" "--width 128")
      F=$(rep1 "$F" "--latent-sphere true" "--latent-sphere true --mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1")
      WHAT="# cf#513 [S64-muP-1.45M], 2026-12-25 (run_brief_4runs.md of the cf#528 orchestrator, the go of the cf#513 orchestrator):
# the FLAGS of [S64] (s64_ref/run_cf-513ar.env) with --width 128 --heads 4 and --mup true --mup-base-width 64 --mup-base-layers 3
# --mup-init-input 1 --mup-init-output 1, on cf-528e."
    fi
    F=$(rep1 "$F" "--run-name $old" "--run-name $RUN")
    WHAT="$WHAT
# Code 4f5f4dc7 of feature/contrastive-forecasting-513-sigrege01 (cf#513), seed 1, 80k steps, D2Z 80k. The other lines: those of
# the [S64] box run.env, with the code 4f5f4dc7 for the trainer, the heads and the scores, no Hub token, HF_HUB_OFFLINE=1 (the
# local copy /workspace/gift), STOPS 10 20 40 80 (no 60k), MAX_HEADS=4 (4 GPUs) and NUMPY_MADVISE_HUGEPAGE=0 (as runs 3b and 3c)."
    BODY=$(printf 'RUN=%s\nFLAGS="%s"\n' "$RUN" "$F"; grep -v '^#' "$REF" | grep -v -E '^(RUN|FLAGS)=' \
      | sed -E -e "s#^CODE=/workspace/cf513/code_f2c21236\$#CODE=$CODE#" -e "s#^HEAD_CODE=/workspace/cf513/code_f2c21236\$#HEAD_CODE=$CODE#" \
               -e 's#^HF_TOKEN_FILE=.*$#HF_TOKEN_FILE=#' -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=4/' -e 's/^STOPS=.*$/STOPS="${STOPS:-10 20 40 80}"/'
      echo 'export HF_HUB_OFFLINE=1'; echo 'export NUMPY_MADVISE_HUGEPAGE=0') ;;
  3clean)
    [ -n "$COMMIT" ] || { echo "3clean: give the commit"; exit 2; }
    SHA=$(git -C "$WT" rev-parse --short=8 "$COMMIT"); REF=$R3B_ENV; CODE=/workspace/code_$SHA; STOPS="10 20 40 60 80"
    PR_ENV=$T/run3clean.env; git -C "$WT" show "$SHA:reports/2026-12-23_sigreg_time_axis/scripts/run3clean.env" > "$PR_ENV"
    RUN=$(src "$PR_ENV" RUN); F=$(src "$PR_ENV" FLAGS)
    [ -n "$RUN" ] && [[ "$F" == *" --run-name $RUN" ]] || { echo "run3clean.env: no RUN, or FLAGS do not end with --run-name RUN"; exit 2; }
    F=$(rep1 "$F" "--schedule linear" "--schedule linear --data-root /workspace/gift")
    WHAT="# cf#528 3Clean (run 3d), 2026-12-25 (run_brief_4runs.md): run 3b with the residual before the sphere
# (--residual-before-sphere true), c = 0.95, on cf-528e. FLAGS: reports/2026-12-23_sigreg_time_axis/scripts/run3clean.env of the
# commit $SHA with --data-root /workspace/gift (as runs 3b and 3c). The other lines: those of run 3b (box_run/<run 3b>/run.env),
# with the code $SHA for the trainer, the heads and the scores, and MAX_HEADS=4 (4 GPUs)."
    BODY=$(printf 'RUN=%s\nFLAGS="%s"\n' "$RUN" "$F"; grep -v '^#' "$REF" | grep -v -E '^(RUN|FLAGS)=' \
      | sed -E -e "s#^CODE=/workspace/code_33e5df3d\$#CODE=$CODE#" -e "s#^HEAD_CODE=/workspace/code_33e5df3d\$#HEAD_CODE=$CODE#" \
               -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=4/') ;;
  *) echo "tag: 3sphere, lrep, mup or 3clean"; exit 2 ;;
esac
D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
mkdir -p "$D"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh; do
  git -C "$WT" show "origin/experiments:$SRC/$f" > "$D/$f"
done
cp -p "$HERE/../runner3c/net_peers.py" "$D/"
printf '%s\n%s\n' "$WHAT" "$BODY" > "$D/run.env"
# cf-528e, 15:4x UTC (RUNNER_NOTES.md): a torch.compile cache of its own for each run
printf '%s\n%s\n' "# cf-528e, 15:4x UTC: a torch.compile cache of its own for each run. The codes 33e5df3d and 4f5f4dc7 declare the operation contrastive_forecasting::attention_backward with 12 and 14 arguments; with the shared cache /tmp/torchinductor_root, the trainer of 3Sphere (33e5df3d) loaded a backward graph of 4f5f4dc7 and stopped at step 50,001. No value of the run changes." \
  "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG" >> "$D/run.env"
{ grep '^#' "$T/score.env"; echo "# cf#528 4 runs on cf-528e ($TAG): the score code of the run, $CODE."
  grep -v '^#' "$T/score.env" | sed -E "s#^SCORE_CODE=/workspace/cf513/code_f2c21236\$#SCORE_CODE=$CODE#"; } > "$D/score.env"
for want in "CODE=$CODE" "HEAD_CODE=$CODE" 'HF_TOKEN_FILE=' 'MAX_HEADS=4' 'TRAIN_LOOKAHEAD=' 'HEAD_LOOKAHEAD=' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'export HF_HUB_OFFLINE=1' 'export NUMPY_MADVISE_HUGEPAGE=0' 'STOP_K=${STOP_K:-80}' \
            "STOPS=\"\${STOPS:-$STOPS}\"" 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"' \
            'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID' "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG"; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
grep -q -x -F "SCORE_CODE=$CODE" "$D/score.env" || { echo "score.env: no SCORE_CODE"; exit 2; }
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN"; exit 2; }
[[ "$(src "$D/run.env" FLAGS)" == *" --run-name $RUN" ]] || { echo "run.env: FLAGS do not end with --run-name RUN"; exit 2; }
grep -q -F -- " --data-root /workspace/gift " <<< " $(src "$D/run.env" FLAGS) " || { echo "run.env: no --data-root /workspace/gift"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env against $REF (no comment lines):"
diff <(grep -v '^#' "$REF") <(grep -v '^#' "$D/run.env") || true
echo "== score.env against the [S64] box score.env (no comment lines):"
diff <(grep -v '^#' "$T/score.env") <(grep -v '^#' "$D/score.env") || true
rm -rf "$T"
echo "$RUN"
