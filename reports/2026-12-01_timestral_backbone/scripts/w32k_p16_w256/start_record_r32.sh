#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_red_brief.md): start_record_c.sh for R32 on cf-513ap (red at window 32,768).
# results/<run>/start_record.txt: the orders, the FLAGS, the 2 checks of the brief (the FLAGS differ from red only in --window,
# --batch-size and --forecast-block; parse_args of c74fa6a4 gives 8 + 8 layers, patch 16, forecast block 64), the code, the box,
# the GPU tests, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_r32.sh > <results/run>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; L=$W/logs
RUN=timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513ap, 2026-12-17"
echo
echo 'The orders: the user (2026-12-17 19:15:12 UTC): "What is the natural equivalent of red for 32k steps? We keep everything the same and rerun with block 1k. Same adjustime timestral rules. So that the only delta between red and the new is just to allow 32k at batch 64." (19:24:04 UTC, on the plan of the orchestrator, a second box): "so this run needs a second box. => Greenlight." (19:26:20 UTC): "Maybe look for non data center option? very high reliability prosumer?" The orchestrator: run_w32k_red_brief.md (R32), train and heads c74fa6a4, scores 8090b8a0, the FLAGS of red with --window 32768 --batch-size 64 --forecast-block 64.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of red (timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k) with the changes below. run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (flags_check.py: each flag that differs from red; \"8k run\" in its text is red here):"
sed -n '/^== the FLAGS check/,$p' "$L/make_run_r32.log" | grep -v '^==' | sed 's/^/  /'
echo "Check 2 of the brief (parse_args of c74fa6a4 on the CPU of elisa, before the start):"
sed 's/^/  /' "$L/parse_check_R32.txt"
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  The code of red (train and heads). The scores: score.py of 8090b8a0 (the Timestral decode), as red."
echo "The box: cf-513ap (vast 66480955, 2x RTX 5090, 32,607 MiB each, not a datacenter host), GPU 0 (CUDA_VISIBLE_DEVICES=0 in the"
echo "  environment of the trainer, nvidia-smi of GPU 0 lists its PID). GPU 1: the heads and the scores. See"
echo "  results/boxes_2026-12-17/box_record.txt."
echo "The GPU tests of code $C8 on GPU 1 of this box (pytest 9.0.1, during the copy):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_c74fa6a4_cf-513ap.log"
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: the GPU use from step ~100 to step 600, near 100 % with no wait):"
grep -E '^(rate|GPU use|CPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
