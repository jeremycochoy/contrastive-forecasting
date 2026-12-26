#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 13:35 UTC, the user allows a third seed of blue): the run folder of
# timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3 under $CF/box_train/ for cf-513bh: the FLAGS
# of blue with the sphere (box_archive/cf-513ar_2026-12-21) with --seed 3 (in place of 1), no --data-root (the Hub stream with the second
# token), code f2c21236, the stops 10 20 40 80. The function one() is that of make_run_bdbe_av.sh.
#   bash make_run_c0s3_av.sh > logs/make_run_c0s3_av.log 2>&1
set -euo pipefail
CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=$CF/runner/box_av
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
C0=${BS}_abC0_seed3
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
one() {  # name source_run source_runenv code stop_k stops flags note
  local run=$1 S=$CF/box_train/$2 SRC=$3 code=$4 stopk=$5 stops=$6 f=$7 note=$8 D=$CF/box_train/$1
  [ ! -e "$D" ] || { echo "$D exists"; exit 2; }
  cmp -s <(grep -v '^#' "$SRC" | grep -E '^(RUN|FLAGS)=') <(grep -v '^#' "$S/run.env" | grep -E '^(RUN|FLAGS)=') || { echo "the elisa run folder of $2 differs from its source"; exit 2; }
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh,score.env} "$D/"
  sed -i -E "s#^SCORE_CODE=/workspace/cf513/code_[0-9a-f]+\$#SCORE_CODE=/workspace/cf513/code_$code#" "$D/score.env"
  { echo "$note"
    echo "RUN=$run"
    echo "FLAGS=\"$f\""
    grep -v '^#' "$S/run.env" | grep -v -E '^(RUN|FLAGS)=' \
      | sed -E -e "s#^(CODE|HEAD_CODE)=/workspace/cf513/code_[0-9a-f]+\$#\\1=/workspace/cf513/code_$code#" \
            -e 's/^export CUDA_VISIBLE_DEVICES=\$\{CUDA_VISIBLE_DEVICES:-[0-9]\} /export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /' \
            -e "s/^STOP_K=.*/STOP_K=\${STOP_K:-$stopk}/" -e "s/^STOPS=.*/STOPS=\"\${STOPS:-$stops}\"/" -e 's/^MAX_HEADS=.*/MAX_HEADS=4/' \
            -e 's/^TRAIN_LOOKAHEAD=.*/TRAIN_LOOKAHEAD=4/'
    grep -q '^export NUMPY_MADVISE_HUGEPAGE=0$' "$S/run.env" || echo "export NUMPY_MADVISE_HUGEPAGE=0"
  } > "$D/run.env"
  for want in "CODE=/workspace/cf513/code_$code" "HEAD_CODE=/workspace/cf513/code_$code" 'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID' \
              "STOP_K=\${STOP_K:-$stopk}" "STOPS=\"\${STOPS:-$stops}\"" 'MAX_HEADS=4' 'TRAIN_LOOKAHEAD=4' 'export NUMPY_MADVISE_HUGEPAGE=0' \
              'TRAIN_ALLOC_CONF=expandable_segments:True' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"'; do
    grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env of $run: no line '$want'"; exit 2; }
  done
  grep -q "^SCORE_CODE=/workspace/cf513/code_$code\$" "$D/score.env" || { echo "score.env of $run: no SCORE_CODE code_$code"; exit 2; }
  echo "== $D: $(ls "$D" | paste -sd' ')"
  echo "== run.env of $run against its source (no comment lines):"; diff <(grep -v '^#' "$SRC") <(grep -v '^#' "$D/run.env") || true
}
SRC_BS=$CF/box_archive/cf-513ar_2026-12-21/cf513/$BS/run.env
f=$(src "$SRC_BS" FLAGS)
for want in " --seed 1 " " --data-root /workspace/gift " "--run-name $BS"; do [ "$(grep -o -F -- "$want" <<< "$f" | wc -l)" = 1 ] || { echo "blue FLAGS: not one '$want'"; exit 2; }; done
f="${f/ --seed 1 / --seed 3 }"; f="${f/ --data-root \/workspace\/gift / }"; f="${f/--run-name $BS/--run-name $C0}"
one "$C0" "$BS" "$SRC_BS" f2c21236 80 "10 20 40 80" "$f" "# cf#513, 2026-12-23: the order of the orchestrator (about 13:35 UTC, the user): a third seed of blue with the sphere (the seed band)
# on cf-513bh (1x RTX 5090): the FLAGS of blue with the sphere with --seed 3, the Hub stream with the second token, code f2c21236. Heads and
# 3 scores at 10k, 20k, 40k and 80k (from the local copy of the box)."
D=$CF/box_train/$C0; sed -i -E "s#^HF_TOKEN_FILE=.*#HF_TOKEN_FILE=/root/.cf513_hf_token2#" "$D/run.env"
grep -q -x "HF_TOKEN_FILE=/root/.cf513_hf_token2" "$D/run.env" || { echo "run.env: no token 2 line"; exit 2; }
echo "== HF_TOKEN_FILE of $C0: the second token"
