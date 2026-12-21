#!/bin/bash
# cf#513, 2026-12-21: the order of the orchestrator (about 18:1x UTC): [S128] goes to cf-513ar, not elisa. It trains alone on GPU 2 after
# the 80k head of [C] + L_rep and its scores, from step 0: timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k,
# the FLAGS of [S64] with --width 128 --heads 8 (8 heads of 16, 3 + 3 layers), --latent-sphere true, --data-root /workspace/gift, code
# f2c21236 (tree md5 867b1101). Its heads run on cf-513at. This script makes $CF/box_train/<S128> from the box folder of S64 (the same
# scripts; run.env with the new FLAGS, RUN and GPU 2). Then the FLAGS check: only --width and --heads differ from S64.
#   bash make_run_s128_ar.sh > logs/make_run_s128_ar.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S=$CF/box_train/$S64; D=$CF/box_train/$S128
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --width 64 --heads 4 " <<< "$flags" || { echo "the S64 FLAGS have no '--width 64 --heads 4'"; exit 2; }
flags=${flags/ --width 64 --heads 4 / --width 128 --heads 8 }
flags="${flags% --run-name *} --run-name $S128"
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,train_lookahead.py,follow_heads.sh,head_lookahead.py,score_one.sh,score.env,oom_guard.sh} "$D/"
{ echo "# cf#513, 2026-12-21: the order of the orchestrator (about 18:1x UTC): [S128] with the sphere goes to cf-513ar, not elisa. The FLAGS"
  echo "# of [S64] with --width 128 --heads 8 (8 heads of 16, 3 + 3 layers), --latent-sphere true, --data-root /workspace/gift, code f2c21236,"
  echo "# from step 0, alone on GPU 2 after the 80k head of [C] + L_rep and its scores. Its heads run on the head box cf-513at."
  sed -n '/^RUN=/,$p' "$S/run.env" | sed -e "s|^RUN=.*|RUN=$S128|" -e "s|^FLAGS=.*|FLAGS=\"$flags\"|" \
    -e 's|^export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} |export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} |' \
    -e 's|^# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 0 (the trainer of this run, beside blue with the sphere).|# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 2 (the trainer of this run, alone).|'; } > "$D/run.env"
grep -q '^export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} ' "$D/run.env" || { echo "run.env of S128: no GPU 2"; exit 2; }
grep -q "^CODE=/workspace/cf513/code_f2c21236\$" "$D/run.env" || { echo "run.env of S128: no CODE f2c21236"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check: S128 against S64"
python3 "$W/flags_check.py" "$S/run.env" "$D/run.env" --width --heads
echo "== make_run_s128_ar: end"
