#!/usr/bin/env bash
# The parity of SIGReg on f of #528 (3Clean), a one-off check: with --sigreg-f-t 0 --sigreg-f-batch 0, the code of this
# checkout gives the losses of the code of 3Clean before it (cdbf3977), bit for bit. 4 sets of flags, on the CPU:
#   s64     the FLAGS of the base run [S64] (#513), with the EMA teacher
#   run2    the FLAGS of run 2: --teacher none --sigreg-h 0 --sigreg-batch 1
#   run3b   the FLAGS of run 3b: --teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1
#   clean   the FLAGS of 3Clean before SIGReg on f: run3b with --residual-before-sphere true --residual-variance 0.95
# Each set runs with a window of 2,048 values and 20 steps (warmup 10), on 2 sets of rows with no read of the Hub:
#   synthetic    synthetic rows only: no --covariates, because it needs real rows
#   covariates   --covariates and the shares of [S64], on the corpus of the tests
#
#   reports/2026-12-23_sigreg_time_axis/scripts/parity_sigreg_f.sh [a new or empty work folder]
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
WORK=${1:-$(mktemp -d /tmp/cf528_parity_f.XXXX)}
OLD=cdbf3977
mkdir -p "$WORK"
if [ -n "$(ls -A "$WORK")" ]; then echo "$WORK is not empty: give a new or empty folder" >&2; exit 1; fi
mkdir -p "$WORK/code_$OLD"
git -C "$REPO" archive "$OLD" -- train.py loss.py model.py kernels.py data.py timestral_blocks.py \
  gift_pretrain_index.json.gz | tar -x -C "$WORK/code_$OLD"
BASE=(--arch timestral --query-tokens --rep-weight 0 --batch-size 64 --mixup-p 0.3 --seed 1 --lr 1e-3
      --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64
      --late-queries off --latent-sphere true)
S64=(--ema-schedule ramp)
RUN2=(--teacher none --sigreg-h 0 --sigreg-batch 1)
RUN3B=(--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1)
CLEAN=("${RUN3B[@]}" --residual-before-sphere true --residual-variance 0.95)
SMALL=(--window 2048 --steps 20 --warmup 10 --device cpu --log-every 5 --save-every 1000 --save-at "" --run-name p)
SYNTHETIC=(--arma-ratio 0.125 --composite-ratio 0.4375 --crossfade-ratio 0.4375)
COVARIATES=(--covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125
            --data-root "$REPO/tests/data/corpus" --data-index "$REPO/tests/data/index.json.gz")
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "new code: $(git -C "$REPO" rev-parse HEAD) and the files of the checkout, with --sigreg-f-t 0 --sigreg-f-batch 0;" \
     "old code: $OLD"
for flags in s64 run2 run3b clean; do
  case $flags in
    s64) FLAGS=("${S64[@]}") ;; run2) FLAGS=("${RUN2[@]}") ;; run3b) FLAGS=("${RUN3B[@]}") ;; clean) FLAGS=("${CLEAN[@]}") ;;
  esac
  for rows in synthetic covariates; do
    if [ "$rows" = synthetic ]; then ROWS=("${SYNTHETIC[@]}"); else ROWS=("${COVARIATES[@]}"); fi
    out=$WORK/$flags/$rows
    mkdir -p "$out"
    for side in old new; do
      code=$REPO NEW=(--sigreg-f-t 0 --sigreg-f-batch 0)
      [ "$side" = old ] && code=$WORK/code_$OLD NEW=()
      (cd "$code" && python3 train.py "${BASE[@]}" "${FLAGS[@]}" "${NEW[@]}" "${ROWS[@]}" "${SMALL[@]}" \
        --save-dir "$out/$side" > "$out/$side.log" 2>&1)
    done
    old=$out/old/p_losses.csv new=$out/new/p_losses.csv
    if cmp -s "$old" "$new"; then verdict="EQUAL, bit for bit"; else verdict="DIFFERENT"; fi
    echo "$flags, $rows: $verdict. $(($(wc -l < "$new") - 1)) rows of $(head -1 "$new" | tr ',' '\n' | wc -l)" \
         "columns. sha256 old $(sha256sum "$old" | cut -c1-16), new $(sha256sum "$new" | cut -c1-16)."
    echo "  columns: $(head -1 "$new")"
  done
done
