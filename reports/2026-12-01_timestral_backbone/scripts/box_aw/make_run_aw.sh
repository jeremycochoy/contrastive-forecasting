#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md, cf-513aw, 2x RTX 5090): the 2 run folders of the box under $CF/box_train/, from
# blue with the sphere. make_run_bn_av.sh of box_av with these changes:
#   GPU 0: [SC64]   = timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
#   GPU 1: [SC128b] = timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k (4 heads of 32: the user,
#          12:1x UTC, for the tuned kernel of head size 32; [S128] has 8 heads of 16)
# The words of the user (12:0x UTC): "On a side machine, could you also train our blue one at size 3+3, like the two small runs we
# did". The FLAGS: those of blue with the sphere (the source run.env below) with the size flags of [S64] or [SC128b] in place of
# "--width 256 --heads 8" (the place of the size flags in the FLAGS of [S64] and [S128]), the new --run-name, and no --data-root
# (the Hub stream: the same draws as the local copy; this box has no copy). The other lines: the source run.env with the GPU of
# the run, TRAIN_LOOKAHEAD=4 (the trainer on the Hub stream, as [F] and [BN] of cf-513av), and the heads on the Hub stream: the
# HEAD_FLAGS of [E] with no --data-root and HEAD_LOOKAHEAD=4 (head_lookahead.py: the same batches, more reads in flight), as the
# head boxes with no copy (cf-513t). MAX_HEADS=2 (2 GPUs). The allocator expandable_segments:True of blue with the sphere.
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh, run.sh and
# score.env: those of the elisa run folder of blue with the sphere (box_train/), whose run.env has the same text as the source.
#   bash make_run_aw.sh > logs/make_run_aw.log 2>&1
set -euo pipefail
CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=$CF/runner/box_aw
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R0=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
SZ0="--width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3"
SZ1="--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3"
SRC=$CF/box_archive/cf-513ar_2026-12-21/cf513/$BS/run.env
S=$CF/box_train/$BS
for r in $R0 $R1; do [ ! -e "$CF/box_train/$r" ] || { echo "$CF/box_train/$r exists"; exit 2; }; done
cmp -s <(grep -v '^#' "$SRC") <(grep -v '^#' "$S/run.env") || { echo "the run.env of $S differs from the source (no comment lines)"; exit 2; }
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
f=$(src "$SRC" FLAGS)
for want in " --width 256 --heads 8 " " --data-root /workspace/gift " "--run-name $BS"; do
  [ "$(grep -o -F -- "$want" <<< "$f" | wc -l)" = 1 ] || { echo "the source FLAGS have not one '$want'"; exit 2; }
done
grep -q -E -- "--(encoder|forecaster)-layers" <<< "$f" && { echo "the source FLAGS have a layer flag"; exit 2; }
hf=$(src "$SRC" HEAD_FLAGS)
[ "$hf" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000" ] || { echo "the source HEAD_FLAGS: $hf"; exit 2; }
mk() {  # $1 the size flags, $2 the run name
  local g="$f"
  g="${g/ --width 256 --heads 8 / $1 }"; g="${g/ --data-root \/workspace\/gift / }"; g="${g/--run-name $BS/--run-name $2}"
  [[ "$g" == *"--run-name $2" ]] || { echo "the run name is not at the end: $g" >&2; return 2; }
  printf %s "$g"
}
F0=$(mk "$SZ0" "$R0"); F1=$(mk "$SZ1" "$R1")
make_train() {  # name flags gpu label size
  local D=$CF/box_train/$1
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh,score.env} "$D/"
  [ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh: no allocator line"; exit 2; }
  grep -q '^SCORE_CODE=/workspace/cf513/code_f2c21236$' "$D/score.env" || { echo "score.env: no SCORE_CODE code_f2c21236"; exit 2; }
  {
  cat <<EOT
# cf#513, 2026-12-22: the words of the user (12:0x UTC): "On a side machine, could you also train our blue one at size 3+3, like the
# two small runs we did". The orchestrator: run_box_aw_blue_small_brief.md (the box cf-513aw, 2x RTX 5090). $4 = blue with the
# sphere ($BS) at $5. The source of the FLAGS: the run.env of blue with the sphere on cf-513ar
# (box_archive/cf-513ar_2026-12-21). Only the size flags, the run name and the data source change: no --data-root (the Hub stream,
# the same draws as the local copy). The heads read the Hub too (no --data-root in HEAD_FLAGS, HEAD_LOOKAHEAD=4): this box has no
# copy of GiftEvalPretrain. Code code_f2c21236 (tree md5 867b1101) for the trainer, the heads and the scores. The stops 10 20 40 60
# 80; each head D2Z 15k (256 rows of 32,768 values), then the scores of score.env (contexts 32,768, 8,192 and 1,024, the Timestral
# decode).
RUN=$1
FLAGS="$2"
EOT
  grep -v '^#' "$SRC" | grep -v -E '^(RUN|FLAGS)=' \
    | sed -e "s/^export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} /export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$3} /" \
          -e 's/^TRAIN_LOOKAHEAD=$/TRAIN_LOOKAHEAD=4/' \
          -e 's/^HEAD_LOOKAHEAD=$/HEAD_LOOKAHEAD=4/' \
          -e 's/^MAX_HEADS=4$/MAX_HEADS=2/' \
          -e 's#^HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"$#HEAD_FLAGS="--covariates --schedule linear --steps 15000"#'
  } > "$D/run.env"
  for want in "export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$3} CUDA_DEVICE_ORDER=PCI_BUS_ID" 'STOPS="${STOPS:-10 20 40 60 80}"' 'TRAIN_LOOKAHEAD=4' \
              'HEAD_LOOKAHEAD=4' 'MAX_HEADS=2' 'TRAIN_ALLOC_CONF=expandable_segments:True' 'CODE=/workspace/cf513/code_f2c21236' \
              'HEAD_CODE=/workspace/cf513/code_f2c21236' 'export NUMPY_MADVISE_HUGEPAGE=0' 'HEAD_FLAGS="--covariates --schedule linear --steps 15000"'; do
    grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env of $1: no line '$want'"; exit 2; }
  done
  echo "== $D: $(ls "$D" | paste -sd' ')"
  echo "== run.env of $1 against the source run.env of $BS (no comment lines):"
  diff <(grep -v '^#' "$SRC") <(grep -v '^#' "$D/run.env") || true
  echo "== the FLAGS check: $1 against $BS (the source)"
  python3 "$W/flags_check.py" "$SRC" "$D/run.env" --width --heads --encoder-layers --forecaster-layers --data-root
}
make_train "$R0" "$F0" 0 "[SC64]" "width 64, 4 heads of 16, 3 + 3 layers (the size of [S64])"
make_train "$R1" "$F1" 1 "[SC128b]" "width 128, 4 heads of 32, 3 + 3 layers (the user, 12:1x UTC: 4 heads of 32 for the tuned kernel of head size 32; [S128] has 8 heads of 16)"
echo "== make_run_aw: end"
