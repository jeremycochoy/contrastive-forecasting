#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md, cf-513as): the 2 run folders of the box under $CF/box_train/, from the folder
# of run C (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k). make_run_ar.sh of box_ar with these runs:
#   1. GPU 0: run C + the latent sphere: the FLAGS of run C with --latent-sphere true (after --late-queries off).
#   2. GPU 1: [C] + L_rep + the latent sphere: the FLAGS of [C] + L_rep (the elisa run.env) with --data-root /workspace/gift (the
#      place in run C: after --schedule linear) and --latent-sphere true.
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh and score.env
# are those of run C; score.env names the code of the sphere commit (SCORE_CODE). run.sh is that of run C with one line more: the
# trainer (only) exports PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF when run.env gives it. Each run takes the allocator of its twin:
# none for run 0 (run C ran with none on cf-513an), expandable_segments:True for run 1 (as [C] + L_rep). The allocator changes no
# math. run.env: CODE and HEAD_CODE code_<sha8>, the HEAD_FLAGS of run C, MAX_HEADS=2 (2 GPUs). Then the FLAGS checks: run 0
# against run C (only --latent-sphere), run 1 against [C] + L_rep (only --latent-sphere and --data-root).
#   bash make_run_as.sh <sha8 of the sphere commit> > logs/make_run_as.log 2>&1
set -euo pipefail
CODE8=${1:?sha8}; CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=/home/jupyter/cf_runs/cf-513/runner/box_as
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
R0=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S=$CF/box_train/$C
[ -d "$W/code_$CODE8" ] || { echo "no $W/code_$CODE8 (the private snapshot)"; exit 2; }
for r in $R0 $R1; do [ ! -e "$CF/box_train/$r" ] || { echo "$CF/box_train/$r exists"; exit 2; }; done
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "$2"' _ "$1" "$2"; }
c_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
rep_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/elisa_train/$REP/run.env")
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
[ "$head_flags" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000" ] || { echo "HEAD_FLAGS of run C: $head_flags"; exit 2; }
# The FLAGS of run 0 and run 1: --latent-sphere true after --late-queries off, the new run name.
F0="${c_flags/ --late-queries off / --late-queries off --latent-sphere true }"; F0="${F0/--run-name $C/--run-name $R0}"
F1="${rep_flags/ --schedule linear / --schedule linear --data-root /workspace/gift }"
F1="${F1/ --late-queries off / --late-queries off --latent-sphere true }"; F1="${F1/--run-name $REP/--run-name $R1}"
for f in "$F0" "$F1"; do
  [ "$(grep -o -- '--latent-sphere true' <<< "$f" | wc -l)" = 1 ] && [ "$(grep -o -- '--data-root /workspace/gift' <<< "$f" | wc -l)" = 1 ] \
    || { echo "FLAGS: no single --latent-sphere true or --data-root: $f"; exit 2; }
done
[[ "$F0" == *"--run-name $R0" ]] && [[ "$F1" == *"--run-name $R1" ]] || { echo "the run names are not at the end"; exit 2; }
common() {  # the lines of run.env after FLAGS: $1 the GPU of the trainer, $2 the allocator of the trainer ("" for none)
cat <<EOT
# The allocator of the trainer only (run.sh). Empty: none, as the twin with no sphere.
TRAIN_ALLOC_CONF=$2
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU $1 (the trainer of this run). A head or a score starts with
# its own CUDA_VISIBLE_DEVICES (jobs_as.sh of elisa). The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$1} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
# 2 GPUs: at most 2 heads at one time on the box (follow_heads.sh counts the heads of all runs).
MAX_HEADS=2
# The heads: those of run C. train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), the local copy
# (--data-root): no look-ahead. The head reads the window, the patch and the sphere of the save.
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$CODE8
# The trainer reads the local copy (--data-root): no look-ahead.
TRAIN_LOOKAHEAD=
EOT
}
make_train() {  # name flags gpu allocator comment
  local D=$CF/box_train/$1
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh} "$D/"
  # score.env of run C with SCORE_CODE of the sphere commit.
  sed "s#^SCORE_CODE=/workspace/cf513/code_e2c14843\$#SCORE_CODE=/workspace/cf513/code_$CODE8#" "$S/score.env" > "$D/score.env"
  echo "# cf-513as (run_box_as_sphere_brief.md): the score code is that of the sphere commit $CODE8 (the brief: its trainers, heads and scores)." >> "$D/score.env"
  # run.sh of run C, with the allocator setting of the trainer after the threads line.
  awk '{print} /^export OMP_NUM_THREADS=\$TRAIN_THREADS/{print "# cf-513as (run_box_as_sphere_brief.md): the allocator setting of the trainer, for the trainer only (TRAIN_ALLOC_CONF of run.env)."; print "[ -n \"${TRAIN_ALLOC_CONF:-}\" ] && export PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF"}' "$S/run.sh" > "$D/run.sh"
  [ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh of $1: no allocator line"; exit 2; }
  { echo "$5"
    echo "RUN=$1"
    echo "FLAGS=\"$2\""
    common "$3" "$4"; } > "$D/run.env"
}
make_train "$R0" "$F0" 0 "" "# cf#513, 2026-12-21: the order of the user (13:26:41 UTC): \"Why the timestral setting was writing in a way that turn off
# latent sphere. It's not good. Fix the code and start on a separate machine [C] + L_rep with latent sphere and [C] + Latent
# sphere. [...] each latent from the encoder has to be normalized on the sphere, period. And then, when the forecaster output a
# new latent, it's also normalized on the sphere. It's normalized after the sigreg [...] We don't normalize the embedded thingy.\"
# The orchestrator: run_box_as_sphere_brief.md (the box cf-513as, 2x RTX 5090). [E] (the code name of the user) = run C + the
# latent sphere: the FLAGS of run C
# ($C) with --latent-sphere true, --data-root /workspace/gift as run C. Code code_$CODE8
# (the sphere commit: train, heads, scores). GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k (256 rows of
# 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral decode)."
make_train "$R1" "$F1" 1 "expandable_segments:True" "# cf#513, 2026-12-21: the order of the user (13:26:41 UTC): \"[...] start on a separate machine [C] + L_rep with latent
# sphere and [C] + Latent sphere.\" The orchestrator: run_box_as_sphere_brief.md (the box cf-513as, 2x RTX 5090). [E+Lrep] (the
# code name of the user) = [C] + L_rep + the latent sphere: the FLAGS of [C] + L_rep ($REP, the elisa run.env)
# with --data-root /workspace/gift (as run C) and --latent-sphere true. The allocator of the trainer: expandable_segments:True,
# as the trainer of [C] + L_rep. Code code_$CODE8 (the sphere commit: train, heads, scores). GPU 1 (the trainer). The stops
# 10 20 40 60 80; each head D2Z 15k (256 rows of 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and
# 1,024, the Timestral decode)."
for r in $R0 $R1; do echo "== $CF/box_train/$r: $(ls "$CF/box_train/$r" | paste -sd' ')"; done
for r in $R0 $R1; do
  grep -q "^SCORE_CODE=/workspace/cf513/code_$CODE8\$" "$CF/box_train/$r/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env of $r"; exit 2; }
  echo "== score.env of $r against score.env of run C:"; diff "$S/score.env" "$CF/box_train/$r/score.env" || true
done
echo "== the FLAGS check 1: run 0 ($R0) against run C ($C)"
python3 "$W/flags_check.py" "$S/run.env" "$CF/box_train/$R0/run.env" --latent-sphere
echo "== the FLAGS check 2: run 1 ($R1) against [C] + L_rep ($REP, the elisa run.env)"
python3 "$W/flags_check.py" "$CF/elisa_train/$REP/run.env" "$CF/box_train/$R1/run.env" --latent-sphere --data-root
echo "== run.sh of run 0 against run.sh of run C"
diff "$S/run.sh" "$CF/box_train/$R0/run.sh" || true
echo "== make_run_as: end"
