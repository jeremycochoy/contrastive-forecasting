#!/bin/bash
# cf#513, 2026-12-21: start_record_small.sh for a sphere run (TAG S64S or S128S). results/<run>/start_record.txt: the orders,
# the FLAGS, the checks of the orchestrator for the sphere runs (a: the args, b: the norms, c: the first step) and those of
# run_small_elisa_brief.md (2: the sizes, 3: the GPU tests, 4: the stream), the parameters, the code, the GPU, the first
# lines of train.log, the 3 numbers of the first 600 steps, the chunk redraws and the 1k check.
#   bash start_record_sphere.sh <TAG> > <results/run>/start_record.txt
set -euo pipefail
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
L=$W/logs; M=$L/make_run_$TAG.log
BRUN=$(TAG=$BASE; source "$W/small_env.sh"; echo "$RUN")
source "$D/run.env" > /dev/null 2>&1 || true
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$D/run.env")
echo "The start of $RUN ($TAG, cf#513) on elisa GPU 0, $(date -u +%F)"
echo
echo "The orders: the user (2026-12-21 12:12 to 12:17 UTC): the recipe of run C with a very small model (3 + 3 layers, width 64 or 128, heads of 16). The orchestrator: run_small_elisa_brief.md. The user (about 13:5x UTC): the new runs train with the latent sphere; (13:58 UTC) start the sphere runs as early as possible. The orchestrator: the FLAGS of $BASE with --latent-sphere true, from step 0, on the sphere commit f2c21236 (the sphere on h and f only)." | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of $BASE ($BRUN) with --latent-sphere true and the new --run-name. The full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check a (args_check_sphere.py: both FLAGS parsed by f2c21236, which makes the sphere the default):"
sed -n '/^Check a/,/^Check 2/p' "$M" | grep -v -E '^Check (a|2)' | sed 's/^/  /'
if [ -s "$L/args_cross_${BASE}_$TAG.txt" ]; then
  echo "  $BASE on its code e2c14843 against $TAG on f2c21236 (args_cross_check.py):"
  sed 's/^/  /' "$L/args_cross_${BASE}_$TAG.txt"
fi
echo "Check 2 of the brief:"
grep -E "^Check 2" "$M" | sed 's/^Check 2: /  /' | fold -s -w 116 | sed '2,$s/^/  /'
echo "The parameters: $(grep -E '^Trainable parameters' "$M" | sed 's/^Trainable parameters: //') trainable parameters (the sphere adds no parameter)."
echo "Checks b and c (sphere_check.py on GPU 0: one batch of 8 rows of 32,768 values; the second step sets random RMSNorm"
echo "  gains of h and f and a random forecast_query, since at init these give the norm sqrt(width) or 0 with no sphere):"
grep -E "^(b1|b2|b3|b4|c )\.|^c\.|^PASS|^FAIL" "$M" | sed 's/^/  /' | cut -c1-200
echo "Check 3 of the brief (gpu_tests_small.sh: the GPU tests of f2c21236 on GPU 0, idle; the head size of $TAG is 16):"
grep -E "^tests/.*(passed|failed)" "$M" | sed 's/^/  /'
grep -E "^  .*(PASSED|FAILED|ERROR)" "$M" | sed -E 's/^  tests\/test_kernels.py::/    /; s/ +\[ *[0-9]+%\]//'
echo "Check 4 of the brief (stream_check.py: the revision of the Hub stream, before the start):"
grep -E "revision|same revision|token in|default route" "$M" | grep -v '^==' | sed 's/^.*stream_check: //; s/^/  /' | cut -c1-200
echo "The code: $CODE (a git worktree of the main checkout at $(git -C "$CODE" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh; md5 of the tree $(cd "$CODE" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32))."
echo "  train_lookahead.py of run C with the timer of data_wait.py, head_lookahead.py of run C with head_memlog.py."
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
echo "  and of the newest save. The heads and the scores (80k, 10k, 20k, 40k, 60k, 3 scores each): the head box cf-513at (the"
echo "  order of the orchestrator, 2026-12-21 about 14:10 UTC). Elisa GPU 0 runs the trainers only."
