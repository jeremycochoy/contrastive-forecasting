#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_w256_brief.md): start_record_p16.sh for run B of cf-513an (width 256, 8 heads of 32).
# results/<run>/start_record.txt: the order, the FLAGS, the 2 checks of the brief (the FLAGS differ from run 1 only in --width;
# 8 heads of 32 and the fused kernels), the code, the box, the kernel tests of e2c14843, the first lines of train.log, the first
# steps and the 1k check.
#   bash start_record_b.sh > <results/run>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; L=$W/logs
RUN=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513an, 2026-12-17"
echo
echo 'The order: the user (2026-12-17, about 10:00 UTC): "Lets go with 8*32 heads (you may need an extra kernel for this specific shape, to speed up), and we will train our 6+6 with this 8*32 latent on patch 32 and window size 32k. This two runs together (the one I asked and this new one) will exploe two direction: Does smaller patch help and does higher letent dimension help." The orchestrator: run_w32k_w256_brief.md (run B), code e2c14843, the FLAGS of run 1 with --width 256.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of run 1 (timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k) with the changes below. run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (flags_check.py: each flag that differs from run 1; \"8k run\" in its text is run 1 here):"
sed -n '/^== the FLAGS check/,$p' "$L/make_run_b.log" | grep -v '^==' | sed 's/^/  /'
echo "Check 2 of the brief (8 heads of 32 and the fused kernels). train.py prints no line on them, so fused_check.py builds the"
echo "  model as the trainer does (train.parse_args and train.build of e2c14843 on GPU 1, before the start):"
grep -v '^$' "$L/fused_check_$RUN.txt" | sed 's/^/  /'
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  Against 8090b8a0 (the score code of run 1 and of run A): only kernels.py and tests/test_kernels.py; the kernels of all"
echo "  heads also take the head size 32. score.py, train.py and model.py are the same."
echo "The box: cf-513an (vast 66392623, 2x RTX 5090, 32,607 MiB each), GPU 1 (CUDA_VISIBLE_DEVICES=1 in the environment of the"
echo "  trainer, nvidia-smi of GPU 1 lists its PID). GPU 0: run A. See results/boxes_2026-12-17/box_record.txt."
echo "The kernel tests of code $C8 on GPU 1 (pytest 9.0.1, 2026-12-17 about 10:20 UTC, before the start):"
echo "  tests/test_kernels.py: $(grep -E '[0-9]+ passed' "$L/test_kernels_e2c14843_cf-513an.log" | sed -E 's/^=+ //; s/ =+$//')"
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: the GPU use from step ~100 to step 600, near 100 % with no wait):"
grep -E '^(rate|GPU use|CPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
