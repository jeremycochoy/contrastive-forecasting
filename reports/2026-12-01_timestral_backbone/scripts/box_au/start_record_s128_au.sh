#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): results/<S128>/start_record.txt (start_record_s128_ar.sh of box_ar for the start on GPU 0
# of cf-513au). The order, the FLAGS, the checks of the brief (the resolved args against [S64], the norms and the first step on the GPU),
# check 4 (the first batch), the code f2c21236, the box, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_s128_au.sh > <results/S128>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs
RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$W/runs/$RUN/run.env")
echo "The start of $RUN (cf#513) on cf-513au, 2026-12-21"
echo
echo 'The order of the user (20:0x UTC, through the orchestrator, run_box_au_small_brief.md): [S128] (width 128) from step 0 on GPU 0 of cf-513au as soon as the box is READY. The FLAGS of [S64] with --width 128 --heads 8, --latent-sphere true, --data-root /workspace/gift. The heads and the 3 scores of each save as soon as the save exists, for the fit of the scaling laws.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the folder of cf-513ar (box_train/<S128>/, make_run_s128_ar.sh: the FLAGS of [S64] with --width 128 --heads 8) with the"
echo "  default GPU 0 and MAX_HEADS=2 (make_runs_au.sh). run_folder_cf-513au/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The FLAGS strings (flags_check.py of cf-513ar; \"ref run\" in its text is [S64]):"
sed -n '/^== the FLAGS check/,/^== make_run_s128_ar: end/p' "$CF/runner/box_ar/logs/make_run_s128_ar.log" | sed '$d' | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "The resolved args (args_check_s128_au.py: [S128] of this folder and [S64] of cf-513ar, both code f2c21236, on the CPU of elisa):"
sed 's/^  /    /; s/^\([^ ]\)/  \1/' "$L/args_check_s128_au.txt"
echo "The sphere on the GPU (sphere_check_ar.py on GPU 0 of the box before the start: the model of the run, its first batch from the"
echo "  local copy, random RMSNorm scales and a random query vector as in tests/test_sphere.py of f2c21236):"
grep -v -E "Warning|warn|Triggered internally|^  check\(" "$L/sphere_check_$RUN.txt" | sed 's/^/  /'
echo "Check 4 (the data): the local copy /workspace/gift at the revision 6830b624 (check_local_copy.py --sha256 PASS, the first 3"
echo "  batches of the head stream = the Hub stream: logs/READY_cf-513au)."
grep -E '^check 4: ' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only (as [S64])."
echo "The code: /workspace/cf513/code_f2c21236 on the box, tree md5 867b110165b564c0f8679e4cef118c78 (the snapshot of the orchestrator,"
echo "  paper/ included: logs/code_f2c21236_cf-513au.log)."
echo "The box: cf-513au (vast 67185863, 2x RTX 5090), GPU 0 (CUDA_VISIBLE_DEVICES=0 in the environment of the trainer, nvidia-smi"
echo "  lists its PID; logs/HOLD_gpu0 keeps the dispatcher off GPU 0). See results/boxes_2026-12-21/box_record_cf-513au.txt."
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
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save. The heads and the scores: cf-513au (jobs_au.sh)."
