#!/bin/bash
# cf#513, 2026-12-21: results/<run>/resume_record.txt of [S64] with the sphere: its resume from the 20k pair on GPU 0 of cf-513ar,
# beside the trainer of blue with the sphere (the order of the user, about 15:4x UTC, through the orchestrator: no contrastive
# training on elisa). resume_record_rep1c.sh for S64: the order, the FLAGS check, the 20k pair, check_resume, the data, the
# allocator, the code, the box, the first lines of train.log, the first steps of the resume, the rate of blue before and after,
# the continuity and the 25k check.
#   bash resume_record_s64.sh > <results/run>/resume_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
D=$L/first_steps_${RUN}_resume
echo "The resume of $RUN (cf#513) on cf-513ar, 2026-12-21"
echo
echo 'The order: the user (2026-12-21, about 15:4x UTC, through the orchestrator): no contrastive training on elisa. The orchestrator: if 2 processes can share GPU 0 of cf-513ar (its compute mode is Default), resume S64 from its 20k pair on GPU 0 beside blue with the sphere (the peaks 23,836 + about 4,600 MiB stay under 31 GB), with its FLAGS, --resume <the 20k save> and --data-root /workspace/gift, to 80k; check_resume first; its heads stay on cf-513at. Runner 2 stopped the elisa trainer (RTX 4090, the Hub stream) right after its 20k save (its last CSV step 20,200: the steps 20,001 to 20,200 run again on the box).' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of the elisa run (elisa_train/<run>/run.env) with --data-root /workspace/gift (make_run_s64_ar.sh):"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
sed -n '/^== the FLAGS check/,/^== make_run_s64_ar: end/p' "$L/make_run_s64_ar.log" | sed '$d' | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "  supervise.sh adds --resume <the newest whole save> (run.sh): the 20k pair. The resumed trainer writes <run>_r2_* (train.py"
echo "  run_name), next to the elisa files of 20k."
echo "The 20k pair (copy_saves_ar.sh: from elisa to the box, the md5 of each file = the md5 of the S3 record of runner 2):"
grep -E '20k: .*(on the box|before)' "$L/copy_saves_s64.log" | sed -E 's/^[^ ]+ copy_saves_ar S64: 20k: /  /'
echo "check_resume (check_resume_ar.py on the CPU of the box, before the start):"
sed 's/^/  /' "$L/check_resume_$RUN.txt"
echo "The data: the local copy /workspace/gift of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874, the"
echo "  revision of the Hub stream of the elisa part (check_local_copy.py --sha256 PASS; the first 3 batches of the head stream of"
echo "  the local copy have the md5 of the Hub stream). A resume starts a new stream position (train.py seed_position: the real"
echo "  windows that the run read before). Thus the chunk order changes from 20k. The data mix and the flags stay the same."
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only (as the elisa trainer). The heads and"
echo "  the scores: cf-513at."
echo "The code: /workspace/cf513/code_f2c21236 on the box, the files of the elisa snapshot of the run (elisa_code/code_f2c21236) but"
echo "  .git and paper/ (make_run_s64_ar.log). At 16:06 UTC paper/ of git f2c21236 came in (score.py reads it, the trainer does not), and"
echo "  .pytest_cache went: tree md5 867b110165b564c0f8679e4cef118c78, the snapshot of the orchestrator (logs/code_f2c21236_cf-513ar.log)."
echo "The box: cf-513ar (vast 67124392, 4x RTX 5090, 32,607 MiB each, Bulgaria), GPU 0 beside the trainer of blue with the sphere"
echo "  (CUDA_VISIBLE_DEVICES=0 in the environment of the trainer, nvidia-smi of GPU 0 lists its PID). See results/boxes_2026-12-21/box_record.txt."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/resume_checks_$RUN.txt" | cut -c1-240
echo "The first steps of the resume (train_sampler.sh, first_steps.py; GPU 0 holds both trainers, thus the GPU use and the peak count both):"
grep -E '^(rate|GPU use|CPU use|peak|the GPU use|the memory|blue with the sphere before)' "$D/first_steps.txt" | sed 's/^/  /'
if [ -s "$L/blue_rate_with_s64.txt" ]; then echo "The rate of blue with the sphere while S64 runs (its log lines):"; sed 's/^/  /' "$L/blue_rate_with_s64.txt"; fi
echo "The continuity at the resume (the elisa losses CSV, the box losses CSV <run>_r2_losses.csv from 20,001):"
python3 - "$CF/elisa_train/$RUN/checkpoints/${RUN}_losses.csv" "$D/${RUN}_r2_losses.csv" <<'PY' | sed 's/^/  /'
import csv, statistics, sys
o = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[1]))}
n = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[2]))}
b = min(n)
a = b - 1
print(f"the last elisa step {a:,}, the first box step {b:,}; ema_tau {float(o[a]['ema_tau']):.12f} then {float(n[b]['ema_tau']):.12f}; "
      f"rep_w {o[a].get('rep_w')} then {n[b].get('rep_w')}")
lo = [float(o[s]["loss"]) for s in range(a - 999, a + 1)]
first = sorted(n)[:700]
print(f"the mean loss: {statistics.mean(lo):.3f} (elisa, steps {a - 999:,} to {a:,}), {statistics.mean(float(n[s]['loss']) for s in first):.3f} "
      f"(box, steps {first[0]:,} to {first[-1]:,})")
PY
if [ -s "$L/first_save_check_${RUN}_resume.txt" ]; then
  echo "The 25k check (first_save_check.py on the first save of the resume: each AdamW state finite, forecast_query not 0):"
  sed 's/^/  /' "$L/first_save_check_${RUN}_resume.txt"
fi
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 40, 60 and 80 and of the newest save (the saves to 20k are in S3 from elisa)."
