#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md, cf-513ar): the 3 run folders of the box under $CF/box_train/, from the folder of run C
# (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k):
#   1. blue: run C with the loss of the blue contrastive run (run_w32k_c_blue_elisa_brief.md: its FLAGS), with --data-root
#      /workspace/gift as run C (the box brief). GPU 0.
#   2. orange: the FLAGS of blue with --forecast-negatives matched --representation-pair false. GPU 1.
#   3. [C] + L_rep: a folder for the heads and the scores only (the trainer runs on elisa GPU 0, runner 2). Its saves come
#      from elisa (copy_saves_rep1c.sh).
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh and
# score.env are those of run C, unchanged. run.sh is that of run C with one line more: the trainer (only) exports
# PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF (expandable_segments:True, as the trainer of [C] + L_rep: the allocator only). The
# heads and the scores run as those of run C (no allocator setting). run.env: CODE and HEAD_CODE code_e2c14843, the HEAD_FLAGS
# of run C, MAX_HEADS=4 (4 GPUs: one head on each GPU at most). Then the FLAGS checks: blue against run C (only the loss flags
# and --rep-weight differ), orange against blue (only --forecast-negatives and --representation-pair).
#   bash make_run_ar.sh > logs/make_run_ar.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; CODE8=e2c14843
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
S=$CF/box_train/$C
for r in $BLUE $ORANGE $REP; do [ ! -e "$CF/box_train/$r" ] || { echo "$CF/box_train/$r exists"; exit 2; }; done
# The FLAGS of blue: the brief, in its order, with --data-root /workspace/gift after --schedule linear (the place in run C).
BF="--arch timestral --query-tokens --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5"
BF="$BF --ema-schedule ramp --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625"
BF="$BF --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear"
BF="$BF --data-root /workspace/gift --width 256 --heads 8 --patch 16 --forecast-block 64 --late-queries off"
OF="${BF/ --tau 2.5 / --tau 2.5 --forecast-negatives matched --representation-pair false }"
[ "$OF" != "$BF" ] || { echo "no --tau 2.5 in the FLAGS of blue"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
[ "$head_flags" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000" ] || { echo "HEAD_FLAGS of run C: $head_flags"; exit 2; }
rep_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/elisa_train/$REP/run.env")
common() {  # the lines of run.env after FLAGS: $1 the GPU of the trainer (or of no job), $2 the comment of the trainer
cat <<EOT
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU $1 ($2). A head or a score starts with its own
# CUDA_VISIBLE_DEVICES (jobs_ar.sh of elisa). The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$1} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
# 4 GPUs: at most 4 heads at one time on the box (follow_heads.sh counts the heads of all runs).
MAX_HEADS=4
# The heads: those of run C. train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), the local copy
# (--data-root): no look-ahead. The head reads the window and the patch of the save.
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$CODE8
# The trainer reads the local copy (--data-root): no look-ahead.
TRAIN_LOOKAHEAD=
EOT
}
make_train() {  # name flags gpu comment
  local D=$CF/box_train/$1
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,score.env} "$D/"
  # run.sh of run C, with the allocator setting of the trainer after the threads line.
  awk '{print} /^export OMP_NUM_THREADS=\$TRAIN_THREADS/{print "# cf-513ar (run_box_ar_brief.md): the allocator setting of the trainer of [C] + L_rep, for the trainer only."; print "[ -n \"${TRAIN_ALLOC_CONF:-}\" ] && export PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF"}' "$S/run.sh" > "$D/run.sh"
  [ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh of $1: no allocator line"; exit 2; }
  { echo "$4"
    echo "RUN=$1"
    echo "FLAGS=\"$2 --run-name $1\""
    echo "# The allocator of the trainer only (run.sh), as the trainer of [C] + L_rep (run_w32k_c_blue_elisa_brief.md)."
    echo "TRAIN_ALLOC_CONF=expandable_segments:True"
    common "$3" "the trainer of this run"; } > "$D/run.env"
}
make_train "$BLUE" "$BF" 0 "# cf#513, 2026-12-21: the orders of the user (2026-12-20 20:04:50 UTC): \"We may want to try the Blue and orange with D2Z
# to 80k. Same architecture and data as the run C, simply change of the loss to the loss of contrastive blue.\" (19:56:36 UTC):
# \"We are comparing to run C so we don't want to change nay cofounder, we want clean baselines and comparisons.\" The
# orchestrator: run_w32k_c_blue_elisa_brief.md (the FLAGS) and run_box_ar_brief.md (the box cf-513ar, 4x RTX 5090; the local
# copy: --data-root /workspace/gift, as run C). Blue is timestral_w4096_tau25_cw20 (code 151f228f): --loss contrastive
# --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5. --rep-weight 0 of run C goes away (parse_args stops on
# --rep-weight with --loss contrastive). Code code_$CODE8. GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k
# (256 rows of 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral decode)."
make_train "$ORANGE" "$OF" 1 "# cf#513, 2026-12-21: the orders of the user (2026-12-20 20:04:50 UTC): \"We may want to try the Blue and orange with D2Z
# to 80k. Same architecture and data as the run C, simply change of the loss to the loss of contrastive blue.\" (20:04:52 UTC):
# \"And then Orange.\" The orchestrator: run_box_ar_brief.md (the box cf-513ar, 4x RTX 5090): the FLAGS of blue
# ($BLUE) with --forecast-negatives matched --representation-pair false (the loss of orange,
# timestral_w4096_tau25_cw20_matched_norep, code 3ca9ebd8). Code code_$CODE8. GPU 1 (the trainer). The stops 10 20 40 60 80;
# each head D2Z 15k (256 rows of 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral
# decode)."
# [C] + L_rep: the heads and the scores only.
D=$CF/box_train/$REP; mkdir -p "$D"
cp -p "$S"/{follow_heads.sh,head_lookahead.py,score_one.sh,score.env} "$D/"
{ cat <<EOT
# cf#513, 2026-12-21 (run_box_ar_brief.md): the heads and the scores of [C] + L_rep on cf-513ar. The trainer runs on elisa
# GPU 0 (runner 2; its run folder: $CF/elisa_train/$REP). Its saves come from elisa to checkpoints/ of this folder
# (copy_saves_rep1c.sh, md5 = the S3 ETag). Each head as for run C (train_head.py of e2c14843, the HEAD_FLAGS of run C), then
# 3 scores with the Timestral decode at the contexts 32,768, 8,192 and 1,024. No trainer in this folder: FLAGS is that of the
# elisa run, for the record only.
RUN=$REP
FLAGS="$rep_flags"
EOT
common 2 "no trainer on the box for this run"; } > "$D/run.env"
for r in $BLUE $ORANGE $REP; do echo "== $CF/box_train/$r: $(ls "$CF/box_train/$r" | paste -sd' ')"; done
for r in $BLUE $ORANGE $REP; do
  grep -q "^SCORE_CODE=/workspace/cf513/code_$CODE8\$" "$CF/box_train/$r/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env of $r"; exit 2; }
done
echo "== the FLAGS check 1: blue against run C ($C)"
python3 "$W/flags_check.py" "$S/run.env" "$CF/box_train/$BLUE/run.env" --loss --contrastive-weight --sigreg-e --sigreg-h --tau --rep-weight
echo "== the FLAGS check 2: orange against blue"
python3 "$W/flags_check.py" "$CF/box_train/$BLUE/run.env" "$CF/box_train/$ORANGE/run.env" --forecast-negatives --representation-pair
echo "== run.sh of blue against run.sh of run C"
diff "$S/run.sh" "$CF/box_train/$BLUE/run.sh" || true
echo "== make_run_ar: end"
