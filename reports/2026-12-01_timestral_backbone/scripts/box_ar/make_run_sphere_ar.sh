#!/bin/bash
# cf#513, 2026-12-21: the order of the user (about 13:5x UTC, through the orchestrator): blue and orange train with the latent sphere.
# The orchestrator: commit f2c21236 (the latent sphere on h and f only, the default of --arch timestral), the run names
# timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k and
# timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k: the FLAGS of blue and orange with
# --latent-sphere true, from step 0 on GPUs 0 and 1 of cf-513ar. This script makes the 2 folders under $CF/box_train/ from the
# folders of blue and orange (make_run_ar.sh): the same scripts; run.env with the new FLAGS and RUN, CODE and HEAD_CODE
# code_f2c21236; score.env with SCORE_CODE code_f2c21236 (the heads and the scores read the sphere of the save with the code of
# the run). Then the FLAGS checks: only --latent-sphere (and --run-name) differ from blue and orange.
#   bash make_run_sphere_ar.sh > logs/make_run_sphere_ar.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; NEW8=f2c21236
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
OS=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
[ -d "$CF/code_$NEW8" ] || { echo "no snapshot $CF/code_$NEW8"; exit 2; }
make_sphere() {  # old new
  local S=$CF/box_train/$1 D=$CF/box_train/$2 flags
  [ ! -e "$D" ] || { echo "$D exists"; exit 2; }
  flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
  grep -q -- " --late-queries off --run-name $1\$" <<< "$flags" || { echo "the FLAGS of $1 do not end with --late-queries off --run-name"; exit 2; }
  flags="${flags% --run-name *} --latent-sphere true --run-name $2"
  mkdir -p "$D"
  cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh} "$D/"
  { echo "# cf#513, 2026-12-21: the order of the user (about 13:5x UTC, through the orchestrator): blue and orange train with the latent"
    echo "# sphere. The orders of the user of 13:58 UTC: start the sphere runs as early as possible; the checkpoints of the no-sphere runs"
    echo "# go. This run: the FLAGS of $1 with --latent-sphere true (commit $NEW8: the forecaster reads"
    echo "# the latents h at the norm sqrt(width) = 16 and gives f at this norm; e and the query tokens stay as they are). Code code_$NEW8"
    echo "# for the training, the heads and the scores. The stops 10 20 40 60 80; each head D2Z 15k (256 rows of 32,768 values), then the"
    echo "# scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral decode), on a free GPU (jobs_ar.sh of elisa)."
    sed -n '/^RUN=/,$p' "$S/run.env" | sed -e "s|^RUN=.*|RUN=$2|" -e "s|^FLAGS=.*|FLAGS=\"$flags\"|" \
      -e "s|^CODE=/workspace/cf513/code_e2c14843\$|CODE=/workspace/cf513/code_$NEW8|" \
      -e "s|^HEAD_CODE=/workspace/cf513/code_e2c14843\$|HEAD_CODE=/workspace/cf513/code_$NEW8|"; } > "$D/run.env"
  sed -e "s|^SCORE_CODE=/workspace/cf513/code_e2c14843\$|SCORE_CODE=/workspace/cf513/code_$NEW8|" "$S/score.env" > "$D/score.env"
  echo "# cf-513ar (2026-12-21): the sphere runs score with score.py of $NEW8 (the code of the run: it reads the sphere of the save)." >> "$D/score.env"
  for v in "^CODE=/workspace/cf513/code_$NEW8\$" "^HEAD_CODE=/workspace/cf513/code_$NEW8\$" "^RUN=$2\$"; do
    grep -q -E "$v" "$D/run.env" || { echo "run.env of $2: no line $v"; exit 2; }
  done
  grep -q "^SCORE_CODE=/workspace/cf513/code_$NEW8\$" "$D/score.env" || { echo "score.env of $2: no SCORE_CODE code_$NEW8"; exit 2; }
  echo "== $D: $(ls "$D" | paste -sd' ')"
}
make_sphere "$BLUE" "$BS"
make_sphere "$ORANGE" "$OS"
echo "== the FLAGS check: blue with the sphere against blue"
python3 "$W/flags_check.py" "$CF/box_train/$BLUE/run.env" "$CF/box_train/$BS/run.env" --latent-sphere
echo "== the FLAGS check: orange with the sphere against orange"
python3 "$W/flags_check.py" "$CF/box_train/$ORANGE/run.env" "$CF/box_train/$OS/run.env" --latent-sphere
echo "== run.env of blue with the sphere against run.env of blue (the lines after RUN=)"
diff <(sed -n '/^RUN=/,$p' "$CF/box_train/$BLUE/run.env") <(sed -n '/^RUN=/,$p' "$CF/box_train/$BS/run.env") || true
echo "== make_run_sphere_ar: end"
