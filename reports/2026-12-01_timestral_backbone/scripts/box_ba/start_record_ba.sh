#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the start record of one row of the ablation that trains on cf-513ba:
# results/<run>/start_record.txt. The order, the row and its change, the FLAGS, the checks of the brief (the resolved args, the smoke
# test, the GPU tests), the code, the data, the box and the GPU, the first lines of train.log, the first 600 steps (the rate, the data
# wait, the peak memory) and the 1k check. All values come from the logs of runner/box_ba.
#   bash start_record_ba.sh <run> > <results/run>/start_record.txt
set -euo pipefail
RUN=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs
source "$W/lib_ba.sh"; ROW=$(row_of "$RUN") || { echo "no row for $RUN"; exit 2; }
line=$(grep -v '^#' "$ROWS_TSV" | awk -F'\t' -v r="$ROW" '$1 == r'); IFS=$'\t' read -r _ SUF REFN CHANGE <<< "$line"
if [ "$REFN" = EL ]; then REF=$EL; REFNAME="[E+Lrep]"; SRC=box_archive/cf-513as_2026-12-21/cf513/$EL/run.env
else REF=$BS; REFNAME="blue with the sphere"; SRC=box_archive/cf-513ar_2026-12-21/cf513/$BS/run.env; fi
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
G=$(sed -nE 's/^export CUDA_VISIBLE_DEVICES=\$\{CUDA_VISIBLE_DEVICES:-([0-9]+)\}.*/\1/p' "$CF/box_train/$RUN/run.env")
F=$L/first_steps_$RUN/first_steps.txt
echo "The start of row $ROW of the ablation = $RUN (cf#513) on cf-513ba, 2026-12-22"
echo
echo 'The order: the user (2026-12-22 12:1x UTC) starts the L_align ablation with [E+Lrep] as the reference (row 0 is its second seed), and (12:2x UTC) the contrastive ablation with blue with the sphere as the reference. The plan: paper/notes/ablation_plan.md. Each row is the FLAGS of its reference with one change. Nothing else changes. The orchestrator: run_ablation_brief.md (3 boxes of 8x RTX 5090, one shared queue ablation_claims/).' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The row: $ROW (suffix $SUF). The change: ${CHANGE/ -rep-positive/ and no --rep-positive}. The reference: $REFNAME = $REF (the FLAGS of $SRC)." | fold -s -w 118 | sed '2,$s/^/  /'
echo "run_folder/run.env FLAGS:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The checks of the brief, before the start:"
echo "  the resolved args (args_check_ba.py: vars(parse_args(...)) of f2c21236 on the CPU of elisa, against the reference):"
grep -E "^row $ROW \(" "$L/args_check_ba.txt" | sed 's/^/    /'
echo "  the smoke test on cf-513ba (20 steps, batch 64, the local copy, smoke_box.sh):"
grep -E "row $ROW $RUN: " "$L/smoke_ba.txt" | sed -E 's/^GPU ([0-9]+) row [^ ]+ [^ ]+: /    GPU \1: /' | fold -s -w 114 | sed '2,$s/^/      /'
echo "  the GPU tests of f2c21236 on the 8 GPUs of cf-513ba (pytest 9.0.1): $(grep -c 'GPU TESTS f2c21236 on cf-513ba GPU [0-7]: tests/test_kernels.py: 102 passed;tests/test_speed.py: 12 passed;tests/test_timestral_blocks.py: 31 passed' "$L/events.log") of 8 GPUs with 102 + 12 + 31 passed."
echo "The code: f2c21236deeacb1d7044439a2f8360edd685e5d7 (\$CF/code_f2c21236 on elisa, /workspace/cf513/code_f2c21236 on the box, md5"
echo "  of the tree 867b110165b564c0f8679e4cef118c78 on both), for the trainer, the heads and the scores (the Timestral decode)."
echo "The data: the local copy /workspace/gift of GiftEvalPretrain (revision 6830b624), from cf-513ax over the local network (no Hub"
echo "  read on cf-513ba). $(cut -d' ' -f2- "$L/READY_cf-513ba")" | fold -s -w 118 | sed '2,$s/^/  /'
echo "The box: cf-513ba (vast 67321925, 8x RTX 5090, 32,607 MiB each, Ontario), GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment of"
echo "  the trainer, nvidia-smi of GPU $G lists its PID). The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the reference"
echo "  run.env), NUMPY_MADVISE_HUGEPAGE=0 (no change of the math)."
if grep -q "EVENT TRAINER START ABORT $RUN:" "$L/start_$RUN.log"; then
  echo "The first start: $(grep -m 1 "EVENT TRAINER START ABORT $RUN:" "$L/start_$RUN.log" | cut -d' ' -f1) start_ba.sh aborted at the md5 of the code on the box"
  echo "  (an empty md5: 8 trainer starts at one time opened about 24 ssh connections and the sshd of the box refused some). The"
  echo "  code on the box had the right md5 at 13:36 UTC. No run folder and no trainer existed on the box. The runner started"
  echo "  start_ba.sh again at $(grep -E 'start_ba .*: start on GPU' "$L/start_$RUN.log" | tail -n 1 | cut -d' ' -f1) (the second start below)."
fi
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-240
echo "The first 600 steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$F" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt" 2> /dev/null || echo "  (not yet)"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3 with the optimizer"
echo "  files of the stops 10, 20, 40, 80 and of the newest save. Heads at 10k, 20k, 40k and 80k (train_head.py of f2c21236, D2Z 15k,"
echo "  the HEAD_FLAGS of the reference), then 3 scores (the Timestral decode at the contexts 32,768, 8,192 and 1,024)."
