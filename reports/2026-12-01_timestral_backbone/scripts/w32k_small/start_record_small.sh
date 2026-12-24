#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): start_record_rep1c.sh of w32k_c_rep1c for a small run (TAG S64 or S128).
# results/<run>/start_record.txt: the orders, the FLAGS, the 4 checks of the brief, the parameters, the code, the GPU, the
# GPU tests, the first lines of train.log, the 3 numbers of the first 600 steps, the chunk redraws and the 1k check.
#   bash start_record_small.sh <TAG> > <results/run>/start_record.txt
set -euo pipefail
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
L=$W/logs; OLD=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$D/run.env")
echo "The start of $RUN ($TAG, cf#513) on elisa GPU 0, $(date -u +%F)"
echo
echo 'The orders: the user (2026-12-21 12:12:24 UTC): "If you find spare compute, try to run our favorite L align recipie with a very small model, like 64 latent and 4+4 maybe?" (12:12:41 UTC): "sorry 3+3 actually. And 64 or 128 latent I think." (12:17:01 UTC): "if you have 8 atention head at 8 or 4 attention head at 16 you are near optimal at this scale." The orchestrator: run_small_elisa_brief.md: the recipe of run C, only the size changes, S64 first, then S128, one trainer at a time on elisa GPU 0, the Hub stream, code e2c14843.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of run C ($OLD) with --width $WIDTH --heads $HEADS"
echo "  --encoder-layers 3 --forecaster-layers 3 in place of --width 256 --heads 8, and no --data-root. The full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (args_check.py: the resolved args of parse_args of e2c14843 that differ from run C):"
sed -n '/^Check 1/,/^Check 2/p' "$L/make_run_$TAG.log" | grep -v '^Check 2' | sed '1d; s/^  /  /'
echo "Check 2 of the brief:"
grep -E "^Check 2" "$L/make_run_$TAG.log" | sed 's/^Check 2: /  /' | fold -s -w 116 | sed '2,$s/^/  /'
echo "The parameters: $(grep -E '^Trainable parameters' "$L/make_run_$TAG.log" | sed 's/^Trainable parameters: //; s/ (the count of the brief)//') trainable parameters, the count of the brief (run C: 11,531,264 by the same count)."
echo "Check 3 of the brief (gpu_tests_small.sh: the GPU tests of e2c14843 on GPU 0, idle; the head size of $TAG is $((WIDTH / HEADS))):"
grep -E "passed|failed" "$L/gpu_tests_$TAG.log" | grep -v "^  " | sed 's/^/  /'
echo "  The 5 tests of the head size 16 (kernels.attention against scaled_dot_product_attention: the output and the gradients"
echo "  of q, k and v, float32 and bfloat16):"
grep -E "^  .*(PASSED|FAILED|ERROR)" "$L/gpu_tests_$TAG.log" | sed -E 's/^  tests\/test_kernels.py::/    /; s/ +\[ *[0-9]+%\]//'
echo "Check 4 of the brief (stream_check.py: the revision of the Hub stream, before the start):"
grep -E "revision|same revision|URL of data.fetch|token in|default route" "$L/make_run_$TAG.log" | grep -v '^==' | sed 's/^.*stream_check: //; s/^/  /' | cut -c1-240
echo "The code: $CF/code_e2c14843 on elisa (git $(git -C "$CF/code_e2c14843" rev-parse HEAD), md5 of the tree"
echo "  $(cd "$CF/code_e2c14843" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32)). The system python3 of elisa: $(head -n 1 "$L/gpu_tests_$TAG.log" | sed 's/^.*gpu_tests_small: //; s/, GPU 0 before.*$//')."
echo "  train_lookahead.py of run C with a timer around each next() of the batches (data_wait.py: the batches stay the same),"
echo "  head_lookahead.py of run C with the memory log of the heads (head_memlog.py). The other run scripts: those of run C."
echo "The GPU: elisa GPU 0 (RTX 4090, 24,564 MiB), CUDA_VISIBLE_DEVICES=0 and expandable segments in run.env. Tonk gpu-booking"
echo "  of GPU 0. GPU 1 belongs to the Timestral orchestrator: no job of this run on it."
echo "The first lines of train.log:"
grep -E "run.sh:|train_lookahead|parameters|first batch" "$D/logs/train.log" | head -n 4 | sed 's/^/  /' | cut -c1-240
echo "The first 600 steps (first_steps_small.py: train_sampler.sh, data_wait.py, net_sampler_small.sh):"
grep -E '^(rate|GPU use|CPU use|peak|data wait|Hub read)' "$L/first_steps_$TAG.txt" | sed 's/^/  /' | fold -s -w 118 | sed '/^  /!s/^/    /'
echo "$(python3 "$W/redraws.py" "$D/logs/train.log")" | fold -s -w 118 | sed '2,$s/^/  /'
echo "The 1k check (first_save_check.py of w32k_c_rep1c: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$TAG.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. s3_loop_small.sh copies each save to S3"
echo "  (s3://model.artifacts/manual/cf_runs/cf-513/$RUN/ckpt/), with the optimizer files of the stops 10, 20, 40, 60, 80"
echo "  and of the newest save. Then on GPU 0: the heads of 80k, 10k, 20k, 40k, 60k, each with its 3 scores."
