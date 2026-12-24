#!/bin/bash
# cf#513, 2026-12-21: the order of the user (about 13:0x UTC, through the orchestrator): "You can move the [C]+LRep on the box once
# the box is ready." Runner 2 stops the elisa trainer of [C] + L_rep right after its 25k save. This script makes the head folder
# box_train/<run> of make_run_ar.sh a trainer folder for the resume on GPU 2 of cf-513ar:
#   - run.sh (that of blue: run C with the allocator line of the trainer), supervise.sh, stop_at.sh, stop_next_save.sh,
#     train_lookahead.py of run C, and oom_guard.sh (oom_guard_box.sh);
#   - run.env: the FLAGS of the elisa run (elisa_train/<run>/run.env) with --data-root /workspace/gift after --schedule linear
#     (the place in run C), TRAIN_ALLOC_CONF=expandable_segments:True (the allocator of the elisa trainer), GPU 2, the heads
#     and the scores as before (those of run C). supervise.sh finds the newest whole save (the 25k pair): run.sh <25k save>,
#     thus train.py --resume. The resumed trainer writes <run>_r2_* (train.py run_name).
# Then the FLAGS check: only --data-root differs from the elisa run.
#   bash make_run_rep1c_ar.sh > logs/make_run_rep1c_ar.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; CODE8=e2c14843
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
D=$CF/box_train/$REP; E=$CF/elisa_train/$REP
[ -e "$D/run.env" ] && [ ! -e "$D/run.sh" ] || { echo "$D is not the head folder of make_run_ar.sh"; exit 2; }
ef=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$E/run.env")
grep -q -- " --schedule linear --width 256 " <<< "$ef" || { echo "the elisa FLAGS have no '--schedule linear --width 256'"; exit 2; }
bf=${ef/ --schedule linear --width 256 / --schedule linear --data-root \/workspace\/gift --width 256 }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$D/run.env")
cp -p "$CF/box_train/$BLUE/run.sh" "$CF/box_train/$C"/{supervise.sh,stop_at.sh,stop_next_save.sh,train_lookahead.py} "$D/"
cp -p "$W/oom_guard_box.sh" "$D/oom_guard.sh"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-21 (run_box_ar_brief.md, cf-513ar). [C] + L_rep: run C with --rep-weight 1 --rep-positive constant. Its trainer
# ran on elisa GPU 0 (the Hub stream) to the 25k save. The order of the user (about 13:0x UTC, through the orchestrator): "You can
# move the [C]+LRep on the box once the box is ready." This folder resumes it from the 25k pair on GPU 2 of cf-513ar, to 80k:
# the FLAGS of the elisa run with --data-root /workspace/gift (the local copy, at the revision of the Hub stream). A resume
# starts a new stream position (train.py seed_position), thus the chunk order changes again from 25k. The data mix and the
# flags stay the same. The stops 10 20 40 60 80; each head D2Z 15k (256 rows of 32,768 values), then the scores of score.env
# (contexts 32,768, 8,192 and 1,024, the Timestral decode), on GPU 3 or a free GPU (jobs_ar.sh of elisa).
RUN=$REP
FLAGS="$bf"
# The allocator of the trainer only (run.sh), as the elisa trainer of this run.
TRAIN_ALLOC_CONF=expandable_segments:True
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 2 (the trainer of this run). A head or a score starts with its
# own CUDA_VISIBLE_DEVICES (jobs_ar.sh of elisa). The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-2} CUDA_DEVICE_ORDER=PCI_BUS_ID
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
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check: the box FLAGS against the elisa run ($E/run.env)"
python3 "$W/flags_check.py" "$E/run.env" "$D/run.env" --data-root
echo "== run.sh against run.sh of run C"
diff "$CF/box_train/$C/run.sh" "$D/run.sh" || true
echo "== make_run_rep1c_ar: end"
