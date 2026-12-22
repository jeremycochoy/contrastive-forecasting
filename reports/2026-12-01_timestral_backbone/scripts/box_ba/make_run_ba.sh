#!/bin/bash
# cf#513, 2026-12-22: make_run_ax.sh of box_ax (runner [17c306]) for cf-513ba: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): the run folder of one row of the ablation queue. "Each row is the FLAGS of its
# reference with one change. Nothing else changes" (the brief). The row table: rows_ba.tsv (the order of the tables of the brief).
# The references (the brief): [E+Lrep] = timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k (run.env
# of box_archive/cf-513as_2026-12-21) and blue with the sphere = timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
# (run.env of box_archive/cf-513ar_2026-12-21). The run name: the name of the reference with the suffix of the row.
# The FLAGS: those of the reference; a flag of the change that the reference has gets the new value in its place; a new flag goes
# just before --run-name; "-flag" removes the flag and its value (row 16: no --rep-positive); then the new --run-name.
# The other lines of run.env: those of the reference run.env, with the GPU of the trainer (CUDA_VISIBLE_DEVICES default), the head
# stops 10 20 40 80 (the brief: "Heads at 10k, 20k, 40k and 80k"), MAX_HEADS=8 (8 GPUs on the box), and
# NUMPY_MADVISE_HUGEPAGE=0 (the stall fix of cf-513ar, 2026-12-22 01:4x UTC: only the memory advice of numpy, not a value; the
# run.env of blue with the sphere has it). The other files (supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py,
# train_lookahead.py, score_one.sh, stop_next_save.sh, run.sh, score.env): those of the elisa run folder of the reference
# (box_train/<reference>), whose run.env has the text of the archive (checked).
#   bash make_run_ba.sh <row> <GPU> <folder of the run folders>     (it prints the run name on the last line)
set -euo pipefail
ROW=${1:?}; G=${2:?}; DEST=${3:?}
CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=$CF/runner/box_ba
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
line=$(grep -v '^#' "$W/rows_ba.tsv" | awk -F'\t' -v r="$ROW" '$1 == r')
[ -n "$line" ] || { echo "no row $ROW in rows_ba.tsv"; exit 2; }
IFS=$'\t' read -r _ SUF REFN CHANGE <<< "$line"
case $REFN in
  EL) REF=$EL; SRC=$CF/box_archive/cf-513as_2026-12-21/cf513/$EL/run.env ;;
  BS) REF=$BS; SRC=$CF/box_archive/cf-513ar_2026-12-21/cf513/$BS/run.env ;;
  *) echo "row $ROW: no reference $REFN"; exit 2 ;;
esac
RUN=$REF$SUF; S=$CF/box_train/$REF; D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
cmp -s <(grep -v '^#' "$SRC") <(grep -v '^#' "$S/run.env") || { echo "the run.env of $S differs from the source (no comment lines)"; exit 2; }
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
f=$(src "$SRC" FLAGS)
[ "$(grep -o -F -- "--run-name $REF" <<< "$f" | wc -l)" = 1 ] && [[ "$f" == *" --run-name $REF" ]] || { echo "the source FLAGS do not end with one --run-name $REF"; exit 2; }
read -r -a ch <<< "$CHANGE"; i=0
while [ "$i" -lt "${#ch[@]}" ]; do
  t=${ch[$i]}
  if [[ "$t" == -[a-z]* ]]; then   # "-flag": remove --flag and its value
    flag=-$t
    [ "$({ grep -o -E -- " $flag [^ ]+" <<< " $f" || true; } | wc -l)" = 1 ] || { echo "row $ROW: the source FLAGS have not one '$flag <value>' to remove"; exit 2; }
    f=$(sed -E "s/ $flag [^ ]+//" <<< " $f"); f=${f# }; i=$((i + 1)); continue
  fi
  v=${ch[$((i + 1))]:?}
  n=$({ grep -o -E -- "(^| )$t [^ ]+" <<< "$f" || true; } | wc -l)
  if [ "$n" = 1 ]; then f=$(sed -E "s/(^| )$t [^ ]+/\1$t $v/" <<< "$f")
  elif [ "$n" = 0 ]; then f="${f/ --run-name $REF/ $t $v --run-name $REF}"
  else echo "row $ROW: $t $n times in the source FLAGS"; exit 2; fi
  i=$((i + 2))
done
f="${f/--run-name $REF/--run-name $RUN}"
[[ "$f" == *" --run-name $RUN" ]] || { echo "the run name is not at the end: $f"; exit 2; }
mkdir -p "$D"
cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh,score.env} "$D/"
[ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh: no allocator line"; exit 2; }
grep -q '^SCORE_CODE=/workspace/cf513/code_f2c21236$' "$D/score.env" || { echo "score.env: no SCORE_CODE code_f2c21236"; exit 2; }
{
cat <<EOT
# cf#513, 2026-12-22 (run_ablation_brief.md, row $ROW of the ablation): the FLAGS of the reference $REF
# (the run.env of ${SRC#$CF/}) with one change: $CHANGE ("-flag": that flag and its value removed).
# "Each row is the FLAGS of its reference with one change. Nothing else changes" (the brief). The trainer reads the local copy
# /workspace/gift at READY (the brief: no trainer reads the Hub stream). Heads at 10k, 20k, 40k and 80k (D2Z 15k, the HEAD_FLAGS of
# the reference), then 3 scores (score.env: the Timestral decode at the contexts 32,768, 8,192 and 1,024). Every save goes to S3.
RUN=$RUN
FLAGS="$f"
EOT
grep -v '^#' "$SRC" | grep -v -E '^(RUN|FLAGS)=' \
  | sed -E -e "s/^export CUDA_VISIBLE_DEVICES=\\\$\\{CUDA_VISIBLE_DEVICES:-[0-9]+\\} /export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$G} /" \
        -e 's/^STOPS="\$\{STOPS:-10 20 40 60 80\}"$/STOPS="${STOPS:-10 20 40 80}"/' \
        -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=8/'
grep -q -x 'export NUMPY_MADVISE_HUGEPAGE=0' "$SRC" || echo 'export NUMPY_MADVISE_HUGEPAGE=0'
} > "$D/run.env"
for want in "export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$G} CUDA_DEVICE_ORDER=PCI_BUS_ID" 'STOPS="${STOPS:-10 20 40 80}"' 'MAX_HEADS=8' 'TRAIN_LOOKAHEAD=' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'CODE=/workspace/cf513/code_f2c21236' 'HEAD_CODE=/workspace/cf513/code_f2c21236' \
            'export NUMPY_MADVISE_HUGEPAGE=0' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"' 'STOP_K=${STOP_K:-80}'; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN is not $RUN"; exit 2; }
echo "== row $ROW: $D ($(ls "$D" | paste -sd' '))"
echo "== run.env against the source run.env of $REF (no comment lines):"
diff <(grep -v '^#' "$SRC") <(grep -v '^#' "$D/run.env") || true
echo "$RUN"
