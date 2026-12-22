#!/bin/bash
# cf#513, 2026-12-18 (run_w32k_p32fb_brief.md): the run folder $CF/box_train/<fb32 run> from the folder of the dark purple run
# (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k). run.sh, supervise.sh, stop_at.sh,
# follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh and score.env are those of the dark
# purple run, unchanged. run.env: the FLAGS of the dark purple run with "--patch 16 --forecast-block 64" -> "--patch 32
# --forecast-block 32" (blocks of 1 to 32 patches of 32 = 1,024 values at most) and the new --run-name; CODE, HEAD_CODE:
# code_e2c14843; the trainer GPU 0; MAX_HEADS=2. Then the 2 FLAGS checks of the brief: against the dark purple run (only
# --patch, --forecast-block and --run-name differ) and against the patch-32 width-256 run (only --forecast-block and --run-name).
#   bash make_run_fb32.sh > logs/make_run_fb32.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_fb32; CODE8=e2c14843
RUN=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k
OLD=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
P32=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
D=$CF/box_train/$RUN; S=$CF/box_train/$OLD
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --patch 16 --forecast-block 64 " <<< "$flags" || { echo "the dark purple run has no --patch 16 --forecast-block 64"; exit 2; }
flags=${flags/ --patch 16 --forecast-block 64 / --patch 32 --forecast-block 32 }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,score.env} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-18: the orders of the user (15:46:18 UTC): "With 1,024-value forecast blocks => Do we have a patch 32 at this
# training value forecast?" (15:56:17 UTC): "Les try ours win32 6+6 width 256 no L_rep patch 32 instead of 16. The start dark
# purple. You see?" The orchestrator: run_w32k_p32fb_brief.md. The FLAGS: those of $OLD (the dark purple run), with --patch 32
# --forecast-block 32 in place of --patch 16 --forecast-block 64: forecast blocks of 1 to 32 patches of 32 (1,024 values at
# most, as Timestral). They are also the FLAGS of $P32 with --forecast-block 32. Code code_$CODE8. The box: cf-513aq
# (2x RTX 5090), GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k (256 rows of the window of the run), then the
# scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral decode), on GPU 1 or a free GPU (jobs_aq.sh of elisa).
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
grep -q "^SCORE_CODE=/workspace/cf513/code_$CODE8\$" "$D/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check 1: against the dark purple run ($OLD)"
python3 "$W/flags_check.py" "$S/run.env" "$D/run.env" --patch --forecast-block
echo "== the FLAGS check 2: against the patch-32 width-256 run ($P32)"
python3 "$W/flags_check.py" "$CF/box_train/$P32/run.env" "$D/run.env" --forecast-block
