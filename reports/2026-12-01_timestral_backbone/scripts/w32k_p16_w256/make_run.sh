#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_p16_brief.md and the change of the orchestrator of about 10:05 UTC, the design of the user at
# about 10:00 UTC: 6 + 6 layers, only --patch differs from run 1): the run folder $CF/box_train/<run> of the 32k patch-16 run of
# cf-513an, from the
# folder of run 1 (timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k). run.sh, supervise.sh, stop_at.sh,
# follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh and stop_next_save.sh are those of run 1, unchanged.
# run.env: the FLAGS of run 1 with "--patch 32" -> "--patch 16" and the new
# --run-name; CODE, HEAD_CODE: code_8090b8a0; the trainer GPU 0; MAX_HEADS=2 (the 2 GPUs). score.env: that of run 1 (score.py
# of 8090b8a0, the Timestral decode, the contexts full, 8,192 and 1,024). Then 2 checks: the FLAGS differ from run 1 only
# in --patch (and --run-name); no layer flag, as in run 1: the defaults of the loss align of train.py, 6 + 6 layers.
# (unused/make_run_l8.sh: the first folder, 8 + 8 layers, never started.)
#   bash make_run.sh > logs/make_run.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; CODE8=8090b8a0
RUN=timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k
OLD=timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
L8=timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k
D=$CF/box_train/$RUN; S=$CF/box_train/$OLD
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --patch 32 " <<< "$flags" || { echo "run 1 has no --patch 32"; exit 2; }
flags=${flags/ --patch 32 / --patch 16 }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-17: the orders of the user (09:17:54 UTC): "Lets rerun 32k again the no Lrep, at patch 16. Ok?" (09:18:16 UTC,
# on the proposal of the orchestrator, a single 32k run of our best configuration, patch 16, 8 + 8 layers): "Yes we agree, same
# idea. I think it's the most stable / most learning run." The change of the orchestrator (about 10:05 UTC, the design of the user
# at about 10:00 UTC): 6 + 6 layers; the user explores 2 single changes of run 1, this run (patch 16) and a later run (width 256).
# L_rep weight 0, window 32,768, batch 64, 6 encoder and 6 forecaster layers (the defaults, as run 1).
# The FLAGS: those of $OLD (run 1), with --patch 16 in place of --patch 32.
# Code code_$CODE8. The box: cf-513an (2x RTX 5090), GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k
# (256 rows of the window of the run), then the scores of score.env, on the GPU that is free first (jobs_an.sh of elisa).
RUN=$RUN
FLAGS="$flags"
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 0 (the trainer of this run). A head or a score starts
# with its own CUDA_VISIBLE_DEVICES. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=2
# The heads: train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), the local copy (--data-root): no
# look-ahead. The head reads the window and the patch of the save.
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$CODE8
# The trainer reads the local copy (--data-root): no look-ahead.
TRAIN_LOOKAHEAD=
EOT
cp -p "$S/score.env" "$D/score.env"
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== check 1: the FLAGS against run 1 ($OLD)"
python3 "$CF/w32k_ramp/flags_check.py" "$S/run.env" "$D/run.env" --patch
echo "== check 2: the layers (no layer flag, as run 1; parse_args of code_$CODE8 on the CPU gives the layers of the model)"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$D/run.env"); FL1=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
for f in --encoder-layers --forecaster-layers; do grep -q -- "$f" <<< "$FL $FL1" && { echo "FAIL: $f in the FLAGS"; exit 2; }; done
for fl in "$FL1" "$FL"; do (cd "$CF/code_$CODE8" && /home/jupyter/rnd/.venv/bin/python3 -c "
import sys; sys.argv = ['train.py'] + sys.argv[1:]
import train; a = train.parse_args(sys.argv[1:])
print(f'{a.run_name}: encoder layers {a.encoder_layers}, forecaster layers {a.forecaster_layers}, patch {a.patch}, width {a.width}, heads {a.heads}')" $fl) || exit 2; done
echo "PASS: no layer flag in run 1 or in this run; both have 6 encoder and 6 forecaster layers"
