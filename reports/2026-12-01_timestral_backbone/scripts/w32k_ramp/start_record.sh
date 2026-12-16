#!/bin/bash
# cf#513, 2026-12-16: results/<run>/start_record.txt of one run of cf-513am, from the records of start_w32k.sh: the FLAGS
# check of make_runs.sh (the FLAGS differ from those of the 8k run only in the flags of the orders), the first lines of
# train.log (the model line and the first batch), the first steps (first_steps.py) and the start of supervise.sh.
#   bash start_record.sh <run> <8k run> <GPU> "<the orders, one line>" "<the allowed flags>" > <results/run>/start_record.txt
set -euo pipefail
RUN=$1; OLD=$2; G=$3; ORDERS=$4; ALLOW=$5
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_ramp; L=$W/logs
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513am, 2026-12-16"
echo
echo "The orders: $ORDERS" | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of $OLD with the changes below. run_folder/run.env has the full command:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The FLAGS check (flags_check.py of make_runs.sh: each flag that differs from the 8k run):"
python3 "$W/flags_check.py" "$CF/box_train/$OLD/run.env" "$CF/box_train/$RUN/run.env" $ALLOW | sed 's/^/  /'
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "The box: cf-513am, GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment of the trainer, nvidia-smi of GPU $G lists its PID)."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py, logs/first_steps/):"
grep -E '^(rate|GPU use|CPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
