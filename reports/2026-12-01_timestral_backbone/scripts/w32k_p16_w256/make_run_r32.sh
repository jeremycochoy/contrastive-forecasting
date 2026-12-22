#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_red_brief.md, run R32 on a second box): the run folder $CF/box_train/<R32> from the folder of red
# (timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k). run.sh, supervise.sh, stop_at.sh, follow_heads.sh,
# head_lookahead.py, train_lookahead.py, score_one.sh and stop_next_save.sh are those of red, unchanged. run.env: the FLAGS of
# red with "--window 8192" -> "--window 32768 --batch-size 64 --forecast-block 64" and the new --run-name; CODE, HEAD_CODE:
# code_c74fa6a4 (as red); the trainer GPU 0; MAX_HEADS=2. score.env: that of red (score.py of 8090b8a0, the Timestral decode)
# with the contexts full (32,768), 8,192 and 1,024. Then the check of the brief: the FLAGS differ from red only in --window,
# --batch-size and --forecast-block (and --run-name).
#   bash make_run_r32.sh > logs/make_run_r32.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; CODE8=c74fa6a4
RUN=timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
OLD=timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k
D=$CF/box_train/$RUN; S=$CF/box_train/$OLD
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --window 8192 " <<< "$flags" || { echo "red has no --window 8192"; exit 2; }
flags=${flags/ --window 8192 / --window 32768 --batch-size 64 --forecast-block 64 }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-17: the orders of the user (19:15:12 UTC): "What is the natural equivalent of red for 32k steps? We keep
# everything the same and rerun with block 1k. Same adjustime timestral rules. So that the only delta between red and the new is
# just to allow 32k at batch 64." (19:24:04 UTC, on the plan of the orchestrator, a second box): "so this run needs a second box.
# => Greenlight." The orchestrator: run_w32k_red_brief.md (run R32). The FLAGS: those of $OLD (red), with --window 32768
# --batch-size 64 --forecast-block 64 in place of --window 8192: the values of a step stay those of red (64 x 32,768 = 256 x
# 8,192) and the forecast blocks stay 1 to 64 patches of 16 (1,024 values). Code code_$CODE8 (as red). The box: the second box
# of R32, GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k (256 rows of the window of the run), then the scores
# of score.env, on GPU 1 (jobs_an.sh of elisa).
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
sed -e 's#^CONTEXTS="full 1024"#CONTEXTS="full 8192 1024"#' "$S/score.env" > "$D/score.env"
echo '# R32 (2026-12-17): the contexts full (32,768), 8,192 (the window of red) and 1,024.' >> "$D/score.env"
grep -q '^CONTEXTS="full 8192 1024"$' "$D/score.env" && grep -q '^SCORE_CODE=/workspace/cf513/code_8090b8a0$' "$D/score.env" || { echo "score.env: no CONTEXTS or SCORE_CODE"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check against red ($OLD)"
python3 "$CF/w32k_ramp/flags_check.py" "$S/run.env" "$D/run.env" --window --batch-size --forecast-block
