#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_w256_brief.md, run B on cf-513an): the run folder $CF/box_train/<run B> from the folder of run 1
# (timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k). run.sh, supervise.sh, stop_at.sh, follow_heads.sh,
# head_lookahead.py, train_lookahead.py, score_one.sh and stop_next_save.sh are those of run 1, unchanged. run.env: the FLAGS
# of run 1 with "--width 192" -> "--width 256" (--heads 8 stays: 8 heads of 32) and the new --run-name; CODE, HEAD_CODE:
# code_e2c14843; the trainer GPU 1; MAX_HEADS=2. score.env: that of run 1 with SCORE_CODE code_e2c14843 (score.py is that of
# 8090b8a0; e2c14843 changes only kernels.py: its kernels of all heads take the head size 32). Then the FLAGS check: the
# FLAGS differ from run 1 only in --width (and --run-name).
#   bash make_run_b.sh > logs/make_run_b.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; CODE8=e2c14843
RUN=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
OLD=timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
D=$CF/box_train/$RUN; S=$CF/box_train/$OLD
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --width 192 --heads 8 " <<< "$flags" || { echo "run 1 has no --width 192 --heads 8"; exit 2; }
flags=${flags/ --width 192 / --width 256 }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-17: the order of the user (about 10:00 UTC): "Lets go with 8*32 heads (you may need an extra kernel for this
# specific shape, to speed up), and we will train our 6+6 with this 8*32 latent on patch 32 and window size 32k. This two runs
# together (the one I asked and this new one) will exploe two direction: Does smaller patch help and does higher letent dimension
# help." The orchestrator: run_w32k_w256_brief.md (run B). L_rep weight 0, window 32,768, batch 64, patch 32, 6 + 6 layers,
# width 256 with 8 heads of 32. The FLAGS: those of $OLD (run 1), with --width 256 in place of --width 192.
# Code code_$CODE8. The box: cf-513an (2x RTX 5090), GPU 1 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k
# (256 rows of the window of the run), then the scores of score.env, on the GPU that is free first (jobs_an.sh of elisa).
RUN=$RUN
FLAGS="$flags"
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 1 (the trainer of this run). A head or a score starts
# with its own CUDA_VISIBLE_DEVICES. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-1} CUDA_DEVICE_ORDER=PCI_BUS_ID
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
sed -e "s#^SCORE_CODE=/workspace/cf513/code_8090b8a0#SCORE_CODE=/workspace/cf513/code_$CODE8#" "$S/score.env" > "$D/score.env"
cat >> "$D/score.env" <<'EOT'
# Run B (cf-513an, 2026-12-17): score.py of e2c14843 is that of 8090b8a0; e2c14843 changes only kernels.py (head size 32).
EOT
grep -q "^SCORE_CODE=/workspace/cf513/code_$CODE8\$" "$D/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check against run 1 ($OLD)"
python3 "$CF/w32k_ramp/flags_check.py" "$S/run.env" "$D/run.env" --width
