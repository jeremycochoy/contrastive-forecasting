#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): the elisa run folder $CF/elisa_train/<run> of a small run of the recipe of
# run C (S64 or S128). run.sh, supervise.sh, stop_at.sh, stop_next_save.sh, follow_heads.sh, train_lookahead.py and
# score_one.sh are those of run C, unchanged. head_lookahead.py is that of run C with the memory log of runner 2 in its
# __main__ block (head_memlog.py). run.env: the FLAGS of run C with the size flags of the brief ("--width 256 --heads 8" ->
# "--width W --heads H --encoder-layers 3 --forecaster-layers 3"), no "--data-root /workspace/gift" (the Hub stream), the new
# --run-name. The elisa lines of run.env and score.env are those of [C] + L_rep (code e2c14843, GPU 0 only, the Hub token
# file of elisa, the look-ahead of the stream, the expandable segments). Then checks 1 and 2 of the brief and the count of
# the parameters (args_check.py), and check 4 (stream_check.py of w32k_c_rep1c).
#   bash make_run_small.sh S64|S128 > logs/make_run_<S64|S128>.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_small; CODE8=e2c14843
OLD=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
REP=$CF/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
S=$CF/box_train/$OLD
case ${1:?S64 or S128} in
  S64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k; WIDTH=64; HEADS=4; PARAMS=369536;;
  S128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k; WIDTH=128; HEADS=8; PARAMS=1450240;;
  *) echo "give S64 or S128"; exit 2;;
esac
D=$CF/elisa_train/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --width 256 --heads 8 " <<< "$flags" || { echo "run C has no --width 256 --heads 8"; exit 2; }
grep -q -- " --data-root /workspace/gift " <<< "$flags" || { echo "run C has no --data-root /workspace/gift"; exit 2; }
if grep -q -E -- "--(encoder|forecaster)-layers" <<< "$flags"; then echo "run C has layer flags"; exit 2; fi
flags=${flags/ --width 256 --heads 8 / --width $WIDTH --heads $HEADS --encoder-layers 3 --forecaster-layers 3 }
flags=${flags/ --data-root \/workspace\/gift / }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
mkdir -p "$D/logs" "$D/checkpoints" "$D/heads" "$D/eval" "$D/results"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,follow_heads.sh,train_lookahead.py,score_one.sh} "$D/"
cp -p "$REP"/{head_lookahead.py,head_memlog.py} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-21: the orders of the user (12:12:24 UTC): "If you find spare compute, try to run our favorite L align
# recipie with a very small model, like 64 latent and 4+4 maybe?" (12:12:41 UTC): "sorry 3+3 actually. And 64 or 128 latent I
# think." (12:16:43 to 12:17:01 UTC): "if you have 8 atention head at 8 or 4 attention head at 16 you are near optimal at this
# scale." The orchestrator: run_small_elisa_brief.md ($1, $PARAMS parameters). The FLAGS: those of $OLD (run C), with
# --width $WIDTH --heads $HEADS --encoder-layers 3 --forecaster-layers 3 in place of --width 256 --heads 8, and no --data-root:
# the stream reads GiftEvalPretrain from the Hub by HTTP byte range, at the revision of the package index. Code
# code_$CODE8 (train, heads, scores). Elisa GPU 0 only (GPU 1: the Timestral orchestrator). The stops 10 20 40 60 80; after
# the trainer, on GPU 0: the 80k head first, then 10k, 20k, 40k, 60k; each head D2Z 15k (256 rows of 32,768 values), then
# the 3 scores of score.env.
RUN=$RUN
FLAGS="$flags"
CODE=$CF/code_$CODE8
GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
# The read token of the Hub on elisa (mode 600, not in the repository): run.sh, follow_heads.sh and score_one.sh export
# HF_TOKEN from it. They never print it.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-$CF/../cf-482/secrets/hf_token_agent.txt}
# Elisa GPU 0 only. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
# The allocator of PyTorch takes expandable segments (the brief): the flags and the math stay those of run C. The trainer,
# the heads and the scores read this file.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-80 10 20 40 60}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=1
# The heads: train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), as run C with no --data-root: the Hub
# stream, with 4 chunks in flight (head_lookahead.py: the batches stay the same). The head reads the window and the patch of
# the save.
HEAD_FLAGS="--covariates --schedule linear --steps 15000"
HEAD_LOOKAHEAD=4
HEAD_CODE=$CF/code_$CODE8
# The trainer reads the Hub: train_lookahead.py with 4 chunks in flight (the batches stay the same).
TRAIN_LOOKAHEAD=4
EOT
cp -p "$REP/score.env" "$D/score.env"
grep -q "^SCORE_CODE=$CF/code_$CODE8\$" "$D/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== checks 1 and 2, the parameters (args_check.py, the CPU of elisa)"
(cd "$CF/code_$CODE8" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 "$W/args_check.py" "$CF/code_$CODE8" "$S/run.env" \
  "$D/run.env" 3 3 "$WIDTH" "$HEADS" "$PARAMS")
echo "== check 4: the revision of the Hub stream (stream_check.py of w32k_c_rep1c)"
bash -c 'source "$1"; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
  dev=$(ip route show default | awk "{print \$5; exit}")
  echo "$(date -u +%FT%TZ) stream_check: the default route of elisa: $dev, $(cat /sys/class/net/$dev/speed) Mb/s, ingress shaper: $(tc qdisc show dev ifb4$dev 2> /dev/null | grep -o "bandwidth [^ ]*")"
  CUDA_VISIBLE_DEVICES= python3 /home/jupyter/cf_runs/cf-513/w32k_c_rep1c/stream_check.py "$CODE"' _ "$D/run.env"
