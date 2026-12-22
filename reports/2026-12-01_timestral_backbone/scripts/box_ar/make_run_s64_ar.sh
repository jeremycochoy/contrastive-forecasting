#!/bin/bash
# cf#513, 2026-12-21: the order of the user (about 15:4x UTC, through the orchestrator): no contrastive training on elisa. Runner 2
# stopped the elisa trainer of [S64] with the sphere after its 20k save. This script makes $CF/box_train/<S64> for its resume
# on GPU 0 of cf-513ar, beside the trainer of blue with the sphere (the compute mode of GPU 0 is Default: 2 processes share it):
#   - run.sh (that of blue: run C with the allocator line of the trainer), supervise.sh, stop_at.sh, stop_next_save.sh,
#     train_lookahead.py, follow_heads.sh, head_lookahead.py, score_one.sh of run C, oom_guard.sh (oom_guard_box.sh), and
#     score.env of the sphere runs (score code f2c21236; the heads of S64 run on cf-513at);
#   - run.env: the FLAGS of the elisa run (elisa_train/<S64>/run.env) with --data-root /workspace/gift after --schedule
#     linear, TRAIN_ALLOC_CONF=expandable_segments:True (the allocator of the elisa trainer), CODE code_f2c21236, GPU 0.
# supervise.sh finds the newest whole save (the 20k pair): run.sh <20k save>, thus train.py --resume. The resumed trainer
# writes <S64>_r2_*. Then the FLAGS check: only --data-root differs from the elisa run.
#   bash make_run_s64_ar.sh > logs/make_run_s64_ar.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; NEW8=f2c21236
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
D=$CF/box_train/$S64; E=$CF/elisa_train/$S64
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
ef=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$E/run.env")
grep -q -- " --schedule linear --width 64 " <<< "$ef" || { echo "the elisa FLAGS have no '--schedule linear --width 64'"; exit 2; }
bf=${ef/ --schedule linear --width 64 / --schedule linear --data-root \/workspace\/gift --width 64 }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$CF/box_train/$C/run.env")
mkdir -p "$D"
cp -p "$CF/box_train/$BLUE/run.sh" "$CF/box_train/$C"/{supervise.sh,stop_at.sh,stop_next_save.sh,train_lookahead.py,follow_heads.sh,head_lookahead.py,score_one.sh} "$D/"
cp -p "$CF/box_train/$BS/score.env" "$D/score.env"
cp -p "$W/oom_guard_box.sh" "$D/oom_guard.sh"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-21 (cf-513ar). [S64] with the sphere: the recipe of run C with width 64, 4 heads of 16 and 3 + 3 layers, and
# the latent sphere (code $NEW8). Its trainer ran on elisa GPU 0 (the Hub stream) to the 20k save. The order of the user (about
# 15:4x UTC, through the orchestrator): no contrastive training on elisa. This folder resumes it from the 20k pair on GPU 0 of
# cf-513ar, beside the trainer of blue with the sphere, to 80k: the FLAGS of the elisa run with --data-root /workspace/gift (the
# local copy, at the revision of the Hub stream). A resume starts a new stream position (train.py seed_position), thus the chunk
# order changes from 20k. The data mix and the flags stay the same. Its heads run on the head box cf-513at.
RUN=$S64
FLAGS="$bf"
# The allocator of the trainer only (run.sh), as the elisa trainer of this run.
TRAIN_ALLOC_CONF=expandable_segments:True
CODE=/workspace/cf513/code_$NEW8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 0 (the trainer of this run, beside blue with the sphere).
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=4
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$NEW8
TRAIN_LOOKAHEAD=
EOT
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the FLAGS check: the box FLAGS against the elisa run ($E/run.env)"
python3 "$W/flags_check.py" "$E/run.env" "$D/run.env" --data-root
echo "== the code: the box snapshot code_$NEW8 against the elisa snapshot of the run (elisa_code/code_$NEW8), each file but caches"
diff -rq "$CF/code_$NEW8" "$CF/elisa_code/code_$NEW8" -x __pycache__ -x .pytest_cache && echo "the same files" || echo "the files differ (above)"
echo "== make_run_s64_ar: end"
