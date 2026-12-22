#!/bin/bash
# cf#513, 2026-12-20 (run_w32k_c_rep1c_elisa_brief.md): start_record_fb32.sh of w32k_fb32 for run C with L_rep 1 on elisa.
# results/<run>/start_record.txt: the orders, the FLAGS, the 4 checks of the brief, the code, the GPU, the GPU tests, the Hub
# stream, the first lines of train.log, the first steps and the 1k check.
#   bash start_record_rep1c.sh > <results/run>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_c_rep1c; L=$W/logs
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k; D=$CF/elisa_train/$RUN
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$D/run.env")
echo "The start of $RUN (cf#513) on elisa, 2026-12-20"
echo
echo 'The orders: the user (2026-12-20 19:55:11 UTC): "I think lets go with C. If there is spare compute on elisa, train C with L_Rep." (19:56:09 UTC): "once we are done with the L_rep version of C (weight 1, right)" (20:02:27 UTC): "You ar enot renting a box. Elisa can hold." The orchestrator: run_w32k_c_rep1c_elisa_brief.md: L_rep 1 with the positive pair removed (as red and R32), code e2c14843 for the training, the heads and the scores, elisa GPU 0 only, no --data-root (the Hub stream).' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of run C (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k) with"
echo "  --rep-weight 1 --rep-positive constant in place of --rep-weight 0, and no --data-root. run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "Check 1 of the brief (flags_check.py: each flag that differs from run C; \"ref run\" in its text is run C):"
sed -n '/^== check 1/,/^== check 2/p' "$L/make_run_rep1c.log" | grep -v '^== ' | sed 's/^/  /'
echo "Check 2 of the brief (the L_rep FLAGS of R32, timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k):"
sed -n '/^== check 2/,$p' "$L/make_run_rep1c.log" | grep -v '^== ' | sed 's/^/  /'
echo "Check 3 of the brief (parse_args of e2c14843 on the CPU of elisa, before the start):"
sed 's/^/  /' "$L/parse_check.txt" | cut -c1-240
echo "Check 4 of the brief (stream_check.py: the revision of the Hub stream, before the start):"
grep -E "revision|same revision|URL of data.fetch|token in" "$L/stream_check.txt" | sed 's/^/  /' | cut -c1-240
echo "The code: $CF/code_e2c14843 on elisa (git $(git -C "$CF/code_e2c14843" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_e2c14843" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32), as on the box of run C)."
echo "  The system python3 of elisa: $(head -n 1 "$L/gpu_tests.log" | sed 's/^.*gpu_tests: //')."
echo "The GPU: elisa GPU 0 (RTX 4090, 24,564 MiB), CUDA_VISIBLE_DEVICES=0 in run.env. Tonk gpu-booking of GPU 0 (tonk_bookings.txt)."
echo "  GPU 1 belongs to the Timestral orchestrator: no job of this run on it."
echo "The GPU tests of code e2c14843 on GPU 0 (pytest 6.2.5, before the start, GPU 0 idle):"
grep -E "passed|failed" "$L/gpu_tests.log" | sed 's/^/  /'
echo "The Hub stream of elisa before the start (stream_check.py; the elisa link and the other downloads of elisa):"
grep -E "link|one range read|parallel range reads" "$L/stream_check.txt" | sed 's/^.*stream_check: //; s/^/  /'
A1=$D/logs/attempt1
echo "Start 1 (logs_start1/): $(grep -m 1 -E 'supervise: start 1 of' "$A1/supervise.log" | cut -c1-80). The stream start read"
echo "  5.81 GB from the Hub in 19 min 40 s (rchar of the trainer, about 4.9 MB/s); the first batch at 20:34:08 UTC. Step 1 ended"
echo "  (loss $(sed -n 2p "$A1/${RUN}_losses.csv" | cut -d, -f2 | cut -c1-8)). Then, in the backward of step 2:"
grep -m 1 -o "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate [0-9.]* MiB" "$A1/train.log" | sed 's/^/    /'
grep -m 1 -o "this process has [0-9.]* GiB memory in use. Of the allocated memory [0-9.]* GiB is allocated by PyTorch, and [0-9.]* GiB is reserved by PyTorch but unallocated" "$A1/train.log" | sed 's/^/    /'
echo "  nvidia-smi peak of start 1: $(awk -F', ' 'NF==4 && $3+0>m {m=$3+0} END {print m}' "$A1/first_gpu.csv") of 24564 MiB. The runner stopped the supervisor before its restart"
echo "  and told the orchestrator."
echo "Start 2: the order of the orchestrator (about 20:38 UTC): \"Go: start again with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True."
echo "  It changes only the allocator, and the flags and the math stay those of the brief.\" run.env exports it for the trainer,"
echo "  the heads and the scores. The FLAGS do not change (check 1 again: PASS). oom_guard.sh writes the file stop at an out of"
echo "  memory line in train.log, so that supervise.sh starts no new trainer."
echo "  The supervise.sh of start 2: $(grep -m 1 -E 'supervise: start 1 of' "$D/logs/supervise.log" | cut -c1-80)."
echo "The first lines of train.log (start 2):"
grep -E "run.sh:|train_lookahead|parameters|first batch" "$D/logs/train.log" | head -n 4 | sed 's/^/  /' | cut -c1-240
echo "The first steps of start 2 (train_sampler.sh, first_steps.py, read_rate.py; the data wait: the GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait|Hub read|link)' "$L/first_steps.txt" | sed 's/^/  /'
echo "Projection from these numbers (the link share can change): 80k at 0.25 steps/s in about 85 h. A head reads 256 rows a step,"
echo "  thus about 256 / 53 x 21.9 = 106 MB a step and 1.6 TB for 15k steps: about 80 h at 5.5 MB/s."
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. s3_loop.sh copies each save to S3"
echo "  (s3://model.artifacts/manual/cf_runs/cf-513/$RUN/ckpt/), with the optimizer files of the stops 10, 20, 40, 60, 80"
echo "  and of the newest save. Then elisa_jobs.sh on GPU 0: the heads of 80k, 10k, 20k, 40k, 60k, each with its 3 scores."
