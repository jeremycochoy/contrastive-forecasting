#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 20:25 UTC, from the order of the user to run every row): the run folders of
# rows 6 and 10 of the L_align ablation on cf-513av (they do not fit a 32 GB RTX 5090: OOM in the smoke tests of cf-513ax/az).
#   row 6:  <[E+Lrep]>_ab06_gru        = the FLAGS of [E+Lrep] + --patch-embedding gru, GPU 0 after the 80k end of [F];
#   row 10: <[E+Lrep]>_ab10_dropout01  = the FLAGS of [E+Lrep] + --dropout 0.1 (f2c21236 then turns torch.compile off), GPU 1 after
#           the 80k end of [F+Lrep].
# The FLAGS source of run_ablation_brief.md: the run.env of [E+Lrep] in box_archive/cf-513as_2026-12-21/cf513/; the change after
# --latent-sphere true and before --run-name (the place of the other rows, for example _ab08_noconv). The other lines of run.env: those
# of the elisa run folder of [E+Lrep] (code f2c21236, the local copy, the allocator expandable_segments:True), with the GPU of the row,
# STOPS 10 20 40 80, MAX_HEADS 4 and NUMPY_MADVISE_HUGEPAGE=0. The scripts of the run folder: those of [E+Lrep].
#   bash make_run_ab_av.sh > logs/make_run_ab_av.log 2>&1
set -euo pipefail
CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=$CF/runner/box_av
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
SRC=$CF/box_archive/cf-513as_2026-12-21/cf513/$EL/run.env; S=$CF/box_train/$EL
cmp -s <(grep -v '^#' "$SRC" | grep -E '^(RUN|FLAGS)=') <(grep -v '^#' "$S/run.env" | grep -E '^(RUN|FLAGS)=') \
  || { echo "the FLAGS of the elisa run folder of [E+Lrep] differ from the source of the brief"; exit 2; }
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
base=$(src "$SRC" FLAGS)
[ "$(grep -o -F -- " --latent-sphere true --run-name $EL" <<< "$base" | wc -l)" = 1 ] || { echo "the source FLAGS do not end with --latent-sphere true --run-name"; exit 2; }
make_row() {  # suffix change gpu
  local run=${EL}$1 change=$2 g=$3 D=$CF/box_train/${EL}$1 f
  [ ! -e "$D" ] || { echo "$D exists"; exit 2; }
  f="${base/ --latent-sphere true --run-name $EL/ --latent-sphere true $change --run-name $run}"
  mkdir -p "$D"
  cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh,score.env} "$D/"
  { echo "# cf#513, 2026-12-22: the order of the orchestrator (about 20:25 UTC, the order of the user to run every row of the ablation):"
    echo "# row ${1#_ab} of the L_align ablation on cf-513av, GPU $g (it does not fit a 32 GB RTX 5090). The FLAGS of [E+Lrep] ($EL, the run.env of"
    echo "# box_archive/cf-513as_2026-12-21) with $change. Heads and 3 scores at 10k, 20k, 40k and 80k."
    echo "RUN=$run"
    echo "FLAGS=\"$f\""
    grep -v '^#' "$S/run.env" | grep -v -E '^(RUN|FLAGS)=' \
      | sed -e "s/^export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-[0-9]} /export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$g} /" \
            -e 's/^STOPS="${STOPS:-10 20 40 60 80}"$/STOPS="${STOPS:-10 20 40 80}"/' -e 's/^MAX_HEADS=.*/MAX_HEADS=4/'
    grep -q '^export NUMPY_MADVISE_HUGEPAGE=0$' "$S/run.env" || echo "export NUMPY_MADVISE_HUGEPAGE=0"
  } > "$D/run.env"
  for want in "export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-$g} CUDA_DEVICE_ORDER=PCI_BUS_ID" 'STOPS="${STOPS:-10 20 40 80}"' 'MAX_HEADS=4' \
              'TRAIN_ALLOC_CONF=expandable_segments:True' 'CODE=/workspace/cf513/code_f2c21236' 'HEAD_CODE=/workspace/cf513/code_f2c21236' \
              'TRAIN_LOOKAHEAD=' 'export NUMPY_MADVISE_HUGEPAGE=0' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"'; do
    grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env of $run: no line '$want'"; exit 2; }
  done
  echo "== $D: $(ls "$D" | paste -sd' ')"
  echo "== the FLAGS check: $run against [E+Lrep] (the source)"
  python3 "$W/flags_check.py" "$SRC" "$D/run.env" "${change%% *}"
}
make_row _ab06_gru "--patch-embedding gru" 0
make_row _ab10_dropout01 "--dropout 0.1" 1
echo "== make_run_ab_av: end"
