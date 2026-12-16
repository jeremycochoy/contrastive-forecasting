#!/bin/bash
# cf#513, 2026-12-16 (run_w32k_ramp_brief.md and the orders of the orchestrator of about 18:45 UTC): the run folders
# $CF/box_train/<run> of the 3 runs of cf-513am, from the folders of their 8k EMA-ramp runs. The scripts run.sh,
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py and train_lookahead.py are those of the 8k folders,
# unchanged; score_one.sh and stop_next_save.sh come from box/. run.env and score.env are new:
#   FLAGS: the FLAGS of the 8k run, with "--window 8192" -> "--window 32768 --batch-size 64" for the 2 runs at window
#   32,768, then the added flags of the orchestrator, then the new --run-name; CODE, HEAD_CODE and SCORE_CODE:
#   /workspace/cf513/code_<CODE8>; the trainer GPU of each run (the default CUDA_VISIBLE_DEVICES of run.env); MAX_HEADS=4
#   (the 4 GPUs); the heads: HEAD_FLAGS (the head reads the window and the patch of the save); the scores: the contexts
#   full (the window), 8,192 and 1,024 at window 32,768, full (8,192) and 1,024 at window 8,192.
# ALL_EXTRA (optional): flags for all 3 runs, after the flags of each run (the order of the orchestrator after the choice of
# the user, for example --late-queries off).
#   CODE8=<sha8> [ALL_EXTRA="<flags>"] [CF=<root>] bash make_runs.sh
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"; W=/home/jupyter/cf_runs/cf-513/w32k_ramp
CODE8="${CODE8:?}"
HEAD_FLAGS="${HEAD_FLAGS:---covariates --data-root /workspace/gift --schedule linear --steps 15000}"
O0=timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k; O1=timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k
make_one() {  # new run, 8k run, GPU, w32k (yes/no), added flags, contexts, the words of the run
  local run=$1 old=$2 g=$3 w32k=$4 add="$5${ALL_EXTRA:+ $ALL_EXTRA}" ctx=$6 what=$7 D=$CF/box_train/$1 S=$CF/box_train/$2 flags allow
  [ ! -e "$D" ] || { echo "$D exists"; exit 2; }
  flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
  allow=""
  if [ "$w32k" = yes ]; then flags=${flags/--window 8192/--window 32768 --batch-size 64}; allow="--window --batch-size"; fi
  flags="${flags% --run-name *} $add --run-name $run"
  for f in $add; do case $f in --*) allow="$allow $f";; esac; done
  grep -q -- "--run-name $run\$" <<< "$flags" || { echo "the FLAGS of $run do not end with --run-name $run"; exit 2; }
  mkdir -p "$D"
  cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py} "$D/"
  cp -p "$W"/box/{score_one.sh,stop_next_save.sh} "$D/"
  cat > "$D/run.env" <<EOF
# cf#513, 2026-12-16: $what
# The FLAGS: those of $old, $([ "$w32k" = yes ] && echo "with --window 32768 --batch-size 64 and" || echo "with") $add.
# Code code_$CODE8 (--patch 32). The box: cf-513am, GPU $g (the trainer). The stops 10 20 40 60 80; each head D2Z 15k
# (256 rows of the window of the run), then the scores of score.env, on the GPU that is free first (jobs_am.sh of elisa).
RUN=$run
FLAGS="$flags"
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU $g (the trainer of this run). A head or a score starts
# with its own CUDA_VISIBLE_DEVICES. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$g} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=4
# The heads: train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), the local copy (--data-root): no
# look-ahead. The head reads the window and the patch of the save.
HEAD_FLAGS="$HEAD_FLAGS"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$CODE8
# The trainer reads the local copy (--data-root): no look-ahead.
TRAIN_LOOKAHEAD=
EOF
  cat > "$D/score.env" <<EOF
# cf#513: the score code and the contexts of score_one.sh. The results go to eval/<k>k/<label>_<sha8 of SCORE_CODE>/.
# The contexts: full (the window of the backbone) is the label b4, a count n of values (score.py --context n) is b4_c<n>.
SCORE_CODE=/workspace/cf513/code_$CODE8
DECODES="b4"
DECODE_FLAG=0
CONTEXTS="$ctx"
EOF
  python3 "$W/flags_check.py" "$S/run.env" "$D/run.env" $allow
  echo "$D: $(ls "$D" | paste -sd' ')"
}
U='the orders of the user (18:16:50 UTC): "Now run the L Align no Lrep with the bigger window of 32k. I'"'"'m not sure about the batch. We could use batch 64 like timestral I guess." (18:17:04 UTC): "And also the L_align Lrep 1." (18:25:44 UTC): "all the run from now need to use ptch 32."'
U3='the orders of the user (18:25:07 UTC): "if timestral has L layers, example L=8, then our run should do L+L" (18:25:44 UTC): "all the run from now need to use ptch 32."'
make_one timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k "$O0" 0 yes "--patch 32" "full 8192 1024" "$U L_rep weight 0."
make_one timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k "$O1" 1 yes "--patch 32" "full 8192 1024" "$U L_rep weight 1 with a constant positive."
make_one timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k "$O1" 2 no "--patch 32 --encoder-layers 8 --forecaster-layers 8" "full 1024" "$U3 L_rep weight 1 with a constant positive, window 8,192, batch 256, 8 encoder and 8 forecaster layers."
