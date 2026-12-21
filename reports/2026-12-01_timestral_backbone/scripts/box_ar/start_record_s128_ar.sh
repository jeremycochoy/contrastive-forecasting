#!/bin/bash
# cf#513, 2026-12-21: results/<S128>/start_record.txt (start_record_sphere_ar.sh for S128 on GPU 2 of cf-513ar). The order, the
# FLAGS, the checks of the orchestrator (the resolved args against S64, the norms and the first step on the GPU), check 4 (the first
# batch), the code f2c21236, the box, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_s128_ar.sh > <results/S128>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs
RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
echo "The start of $RUN (cf#513) on cf-513ar, 2026-12-21"
echo
echo 'The order of the orchestrator (about 18:1x UTC): [S128] goes to cf-513ar, not elisa. When the 80k head of [C] + L_rep and its scores end on GPU 2, start [S128] alone on GPU 2: the FLAGS of [S64] with --width 128 --heads 8 (8 heads of 16, 3 + 3 layers), --latent-sphere true, --data-root /workspace/gift, code f2c21236 (tree md5 867b1101), from step 0. The checks as for [S64]. Its heads go to the head box cf-513at.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of $S64 (the box folder) with --width 128 --heads 8 (make_run_s128_ar.sh). run_folder/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The FLAGS strings (flags_check.py; \"ref run\" in its text is S64):"
sed -n '/^== the FLAGS check/,/^== make_run_s128_ar: end/p' "$L/make_run_s128_ar.log" | sed '$d' | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "The resolved args (args_check_s128_ar.py: S128 and S64, both code f2c21236, on the CPU of elisa):"
sed 's/^  /    /; s/^\([^ ]\)/  \1/' "$L/args_check_s128_ar.txt"
echo "The sphere on the GPU (sphere_check_ar.py on GPU 2 of the box before the start: the model of the run, its first batch from the"
echo "  local copy, random RMSNorm scales and a random query vector as in tests/test_sphere.py of f2c21236):"
grep -v -E "Warning|warn|Triggered internally|^  check\(" "$L/sphere_check_$RUN.txt" | sed 's/^/  /'
echo "Check 4 (the data): the local copy /workspace/gift at the revision 6830b624 (check_local_copy.py --sha256 PASS)."
grep -E '^check 4: ' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only (as S64)."
echo "The code: /workspace/cf513/code_f2c21236 on the box, tree md5 867b110165b564c0f8679e4cef118c78 (the snapshot of the orchestrator,"
echo "  paper/ included: logs/code_f2c21236_cf-513ar.log)."
echo "The box: cf-513ar (vast 67124392, 4x RTX 5090), GPU 2 alone (CUDA_VISIBLE_DEVICES=2 in the environment of the trainer,"
echo "  nvidia-smi lists its PID; logs/HOLD_gpu2 keeps the dispatcher off GPU 2). See results/boxes_2026-12-21/box_record.txt."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  check 4' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
if [ -s "$L/first_save_check_$RUN.txt" ]; then
  echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
  sed 's/^/  /' "$L/first_save_check_$RUN.txt"
fi
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save. The heads: the head box cf-513at."
