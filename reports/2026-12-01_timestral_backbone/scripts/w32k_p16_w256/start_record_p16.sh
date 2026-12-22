#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_p16_brief.md): start_record.sh of w32k_ramp for the 32k patch-16 run of cf-513an.
# results/<run>/start_record.txt: the orders, the FLAGS, the 2 checks of the brief (the FLAGS differ from run 1 only in
# --patch, --encoder-layers, --forecaster-layers; the layer flags are those of the 8k 8+8 patch-16 run), the code, the box,
# the GPU tests, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_p16.sh > <results/run>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; L=$W/logs
RUN=timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513an, 2026-12-17"
echo
echo 'The orders: the user (2026-12-17 09:17:54 UTC): "Lets rerun 32k again the no Lrep, at patch 16. Ok?" (09:18:16 UTC, on the proposal of the orchestrator: a single 32k run of our best configuration, patch 16, 8 + 8 layers): "Yes we agree, same idea. I think it'"'"'s the most stable / most learning run." The orchestrator: run_w32k_p16_brief.md, code 8090b8a0; its change of about 10:05 UTC (the design of the user at about 10:00 UTC): 6 + 6 layers, the FLAGS of run 1 with only --patch 16. The user explores 2 single changes of run 1: this run (patch 16) and a later run (width 256).' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of run 1 (timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k) with the changes below. run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (flags_check.py: each flag that differs from run 1; \"8k run\" in its text is run 1 here):"
sed -n '/^== check 1/,/^== check 2/p' "$L/make_run.log" | grep -v '^==' | sed 's/^/  /'
echo "Check 2 (the change of about 10:05 UTC: no layer flag, as run 1; parse_args of the code gives 6 + 6 layers):"
sed -n '/^== check 2/,$p' "$L/make_run.log" | grep -v '^==' | sed 's/^/  /'
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  Against the trainer code of run 1 (c74fa6a4): --late-queries has the default off (run 1 and this run give --late-queries"
echo "  off), and roll_out of model.py has the option full_context of score.py. The training step is the same."
echo "The box: cf-513an (vast 66392623, 2x RTX 5090, 32,607 MiB each), GPU 0 (CUDA_VISIBLE_DEVICES=0 in the environment of the"
echo "  trainer, nvidia-smi of GPU 0 lists its PID). GPU 1: run B (width 256), then heads and scores. See results/boxes_2026-12-17/box_record.txt."
echo "The GPU tests of code $C8 on GPU 1 (pytest 9.0.1, $(grep -m 1 'start tests/test_kernels.py' "$L/gpu_tests_cf-513an.log" | cut -c1-20)):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_cf-513an.log"
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: the GPU use from step ~100 to step 600, near 100 % with no wait):"
grep -E '^(rate|GPU use|CPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
