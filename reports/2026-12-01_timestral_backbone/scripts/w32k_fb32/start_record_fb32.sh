#!/bin/bash
# cf#513, 2026-12-18 (run_w32k_p32fb_brief.md): start_record_r32.sh of w32k_p16 for the fb32 run on cf-513aq.
# results/<run>/start_record.txt: the orders, the FLAGS, the 2 checks of the brief (the FLAGS differ from the dark purple run
# only in --patch, --forecast-block and --run-name, and from the patch-32 width-256 run only in --forecast-block and
# --run-name; parse_args of e2c14843 gives 6 + 6 layers, width 256, 8 heads of 32, patch 32, forecast block 32), the code, the
# box, the GPU tests, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_fb32.sh > <results/run>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_fb32; L=$W/logs
RUN=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513aq, 2026-12-18"
echo
echo 'The orders: the user (2026-12-18 15:46:18 UTC): "With 1,024-value forecast blocks => Do we have a patch 32 at this training value forecast?" (15:56:17 UTC): "Les try ours win32 6+6 width 256 no L_rep patch 32 instead of 16. The start dark purple. You see?" The orchestrator: run_w32k_p32fb_brief.md, code e2c14843 for the training, the heads and the scores, the FLAGS of the dark purple run with --patch 32 --forecast-block 32.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of the dark purple run (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k) with the"
echo "  changes below: forecast blocks of 1 to 32 patches of 32 values (1,024 values at most). run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (flags_check.py; \"ref run\" in its text is the reference run named in the line):"
sed -n '/^== the FLAGS check 1/,$p' "$L/make_run_fb32.log" | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "Check 2 of the brief (parse_args of e2c14843 on the CPU of elisa, before the start):"
sed 's/^/  /' "$L/parse_check_fb32.txt"
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  The code of the dark purple run and of the patch-32 width-256 run (train, heads, scores with the Timestral decode)."
echo "The box: cf-513aq (vast 66638474, 2x RTX 5090, 32,607 MiB each, Washington, US), GPU 0 (CUDA_VISIBLE_DEVICES=0 in the"
echo "  environment of the trainer, nvidia-smi of GPU 0 lists its PID). GPU 1: the heads and the scores. See"
echo "  results/boxes_2026-12-18/box_record.txt."
echo "The GPU tests of code $C8 on GPU 1 of this box (pytest 9.0.1, during the data copy, both GPUs idle):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_e2c14843_cf-513aq.log"
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: the GPU use from step ~100 to step 600, near 100 % with no wait):"
grep -E '^(rate|GPU use|CPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
