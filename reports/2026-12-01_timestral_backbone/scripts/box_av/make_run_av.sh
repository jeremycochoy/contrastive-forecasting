#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md, cf-513av): the 2 run folders of the box under $CF/box_train/, from the folders of [E]
# and [E+Lrep] (cf-513as). make_run_as.sh of box_as with these runs:
#   1. GPU 0: [F] = [E] with muP based on [E]: the FLAGS of [E] with --width 512 and the 5 muP flags (after --latent-sphere true).
#   2. GPU 1: [F+Lrep] = [E+Lrep] with muP based on [E]: the FLAGS of [E+Lrep] with the same changes.
# The 5 muP flags: --mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1 (the PR comment
# 7946330756 of the implementer: at width 256 they change nothing; at width 512 they set the attention scale sqrt(32) / 64, the
# rate 5e-4 and the weight decay 0.2 for most hidden weights). The FLAGS must be equal to the strings of the PR comment.
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh and run.sh are
# those of the twin ([E] or [E+Lrep]); run.sh exports TRAIN_ALLOC_CONF of run.env for the trainer only. Each run takes the
# allocator of its twin: none for [F] (as [E]), expandable_segments:True for [F+Lrep] (as [E+Lrep]). The allocator changes no math.
# score.env names the code 3f3945b4 (SCORE_CODE). run.env: CODE and HEAD_CODE code_3f3945b4, the HEAD_FLAGS of [E], MAX_HEADS=4
# (4 GPUs), and NUMPY_MADVISE_HUGEPAGE=0 (the fix of cf-513ar, 2026-12-22 01:33 UTC: numpy madvises huge pages for arrays of 4 MB
# or more, and on a host with memory compaction each fault waits; the heads stalled; no change of the math). Then the FLAGS
# checks: [F] against [E], [F+Lrep] against [E+Lrep] (only --width and the 5 muP flags).
#   bash make_run_av.sh > logs/make_run_av.log 2>&1
set -euo pipefail
CODE8=3f3945b4; CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=/home/jupyter/cf_runs/cf-513/runner/box_av
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
MUP="--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1"
# The FLAGS of the PR comment 7946330756, word for word.
PR0="--arch timestral --query-tokens --rep-weight 0 --ema-schedule ramp --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --data-root /workspace/gift --width 512 --heads 8 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1 --run-name timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
PR1="--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule ramp --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --data-root /workspace/gift --width 512 --heads 8 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1 --run-name timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
[ -d "$W/code_$CODE8" ] || { echo "no $W/code_$CODE8 (the private snapshot)"; exit 2; }
for r in $R0 $R1; do [ ! -e "$CF/box_train/$r" ] || { echo "$CF/box_train/$r exists"; exit 2; }; done
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
e_flags=$(src "$CF/box_train/$E/run.env" FLAGS); el_flags=$(src "$CF/box_train/$EL/run.env" FLAGS)
head_flags=$(src "$CF/box_train/$E/run.env" HEAD_FLAGS)
[ "$head_flags" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000" ] || { echo "HEAD_FLAGS of [E]: $head_flags"; exit 2; }
[ "$(src "$CF/box_train/$EL/run.env" HEAD_FLAGS)" = "$head_flags" ] || { echo "HEAD_FLAGS of [E+Lrep] differ from [E]"; exit 2; }
mk() {  # the FLAGS of the twin $1 -> width 512, the muP flags after --latent-sphere true, the run name $3 in place of $2
  local f="$1"
  [ "$(grep -o -- ' --width 256 ' <<< "$f" | wc -l)" = 1 ] && [ "$(grep -o -- ' --latent-sphere true ' <<< "$f" | wc -l)" = 1 ] \
    || { echo "FLAGS of $2: no single --width 256 or --latent-sphere true" >&2; return 2; }
  f="${f/ --width 256 / --width 512 }"; f="${f/ --latent-sphere true / --latent-sphere true $MUP }"; f="${f/--run-name $2/--run-name $3}"
  printf %s "$f"
}
F0=$(mk "$e_flags" "$E" "$R0"); F1=$(mk "$el_flags" "$EL" "$R1")
[ "$F0" = "$PR0" ] || { echo "the FLAGS of [F] are not those of the PR comment: $F0"; exit 2; }
[ "$F1" = "$PR1" ] || { echo "the FLAGS of [F+Lrep] are not those of the PR comment: $F1"; exit 2; }
echo "== the FLAGS of [F] and [F+Lrep] = the strings of the PR comment 7946330756 (word for word)"
common() {  # the lines of run.env after FLAGS: $1 the GPU of the trainer, $2 the allocator of the trainer ("" for none)
cat <<EOT
# The allocator of the trainer only (run.sh). Empty: none, as the twin ([E]).
TRAIN_ALLOC_CONF=$2
CODE=/workspace/cf513/code_$CODE8
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_one.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU $1 (the trainer of this run). A head or a score starts with
# its own CUDA_VISIBLE_DEVICES (jobs_av.sh of elisa). The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$1} CUDA_DEVICE_ORDER=PCI_BUS_ID
# cf-513ar (2026-12-22 01:33 UTC): no huge pages for the numpy arrays (the heads stalled in memory compaction). No change of the math.
export NUMPY_MADVISE_HUGEPAGE=0
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-10 20 40 60 80}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
# 4 GPUs: at most 4 heads at one time on the box (follow_heads.sh counts the heads of all runs; jobs_av.sh gives one job to a GPU).
MAX_HEADS=4
# The heads: those of [E]. train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), the local copy
# (--data-root): no look-ahead. The head reads the window, the patch, the sphere and the muP scales of the save.
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$CODE8
# The trainer reads the local copy (--data-root): no look-ahead.
TRAIN_LOOKAHEAD=
EOT
}
make_train() {  # name twin flags gpu allocator comment
  local D=$CF/box_train/$1 S=$CF/box_train/$2
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh} "$D/"
  [ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh of $1: no allocator line"; exit 2; }
  sed "s#^SCORE_CODE=/workspace/cf513/code_f2c21236\$#SCORE_CODE=/workspace/cf513/code_$CODE8#" "$S/score.env" > "$D/score.env"
  echo "# cf-513av (run_box_av_f_brief.md): the score code is that of 3f3945b4, the code of the trainer (the brief: the head and the scores of each stop with the code of the trainer at that stop)." >> "$D/score.env"
  { echo "$6"
    echo "RUN=$1"
    echo "FLAGS=\"$3\""
    common "$4" "$5"; } > "$D/run.env"
}
make_train "$R0" "$E" "$F0" 0 "" "# cf#513, 2026-12-22: the order of the user (08:37:41 UTC): \"I think I want to try [F] and [F+Lrep] which are E and
# E+Lrep, exactly the same configuration, but muPDepth configured so that trainng with muP at there current size change nothing,
# but when we double the head size to 64, then muPDepth kick in and adjust the LR and parameters. [...] The two runs runing at the
# same time on a new machine and head scoring as soon as they come\". The orchestrator: run_box_av_f_brief.md (the box cf-513av,
# 4x RTX PRO 6000 WS). [F] = [E] ($E) with --width 512 (8 heads of 64) and muP based on [E]
# ($MUP), the FLAGS of the PR comment 7946330756. Code code_$CODE8 (the trainer; the head and the scores of each stop: the
# code of the trainer at that stop). GPU 0 (the trainer). The stops 10 20 40 60 80; each head D2Z 15k (256 rows of 32,768
# values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral decode)."
make_train "$R1" "$EL" "$F1" 1 "expandable_segments:True" "# cf#513, 2026-12-22: the order of the user (08:37:41 UTC): \"[...] try [F] and [F+Lrep] which are E and E+Lrep, exactly
# the same configuration, but muPDepth configured so that trainng with muP at there current size change nothing [...]\". The
# orchestrator: run_box_av_f_brief.md (the box cf-513av, 4x RTX PRO 6000 WS). [F+Lrep] = [E+Lrep] ($EL)
# with --width 512 (8 heads of 64) and muP based on [E] ($MUP), the FLAGS of the PR comment 7946330756. The allocator of the
# trainer: expandable_segments:True, as the trainer of [E+Lrep]. Code code_$CODE8. GPU 1 (the trainer). The stops 10 20 40 60
# 80; each head D2Z 15k (256 rows of 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the
# Timestral decode)."
for r in $R0 $R1; do echo "== $CF/box_train/$r: $(ls "$CF/box_train/$r" | paste -sd' ')"; done
for pair in "$E:$R0" "$EL:$R1"; do
  t=${pair%%:*}; r=${pair#*:}
  grep -q "^SCORE_CODE=/workspace/cf513/code_$CODE8\$" "$CF/box_train/$r/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env of $r"; exit 2; }
  echo "== score.env of $r against score.env of $t:"; diff "$CF/box_train/$t/score.env" "$CF/box_train/$r/score.env" || true
  echo "== run.env of $r against run.env of $t (no comment lines):"; diff <(grep -v '^#' "$CF/box_train/$t/run.env") <(grep -v '^#' "$CF/box_train/$r/run.env") || true
  for f in supervise.sh stop_at.sh follow_heads.sh head_lookahead.py train_lookahead.py score_one.sh stop_next_save.sh run.sh; do
    cmp -s "$CF/box_train/$t/$f" "$CF/box_train/$r/$f" || { echo "$f of $r differs from $t"; exit 2; }
  done
  echo "== $r: supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh, run.sh = those of $t"
done
FLAGSOK="--width --mup --mup-base-width --mup-base-layers --mup-init-input --mup-init-output"
echo "== the FLAGS check 1: [F] ($R0) against [E] ($E)"
python3 "$W/flags_check.py" "$CF/box_train/$E/run.env" "$CF/box_train/$R0/run.env" $FLAGSOK
echo "== the FLAGS check 2: [F+Lrep] ($R1) against [E+Lrep] ($EL)"
python3 "$W/flags_check.py" "$CF/box_train/$EL/run.env" "$CF/box_train/$R1/run.env" $FLAGSOK
echo "== make_run_av: end"
