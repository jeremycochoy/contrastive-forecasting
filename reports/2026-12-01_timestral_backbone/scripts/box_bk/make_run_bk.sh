#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, PR #527): the run folder of [L9-Fixed] under $CF/box_train/, from the elisa run folder
# of [L9] (box_train/<[L9]>, the scripts of the [L9] boxes cf-513bd, be and bg). In run.env:
#   - FLAGS: line 7 of the run.env of box_files_cf-513bc of [L9], with the run name of [L9-Fixed] in place of that of [L9] (only change);
#   - the code 756450d0 for the trainer, the heads and the scores (its --mup true: muP for the width, Depth-muP for the depth);
#   - the Hub stream (no --data-root), the token of [L9] (HF_TOKEN_FILE=/root/.cf513_hf_token2), TRAIN_LOOKAHEAD=4;
#   - STOP_K 130 (D2Z to 130k); head stops 10 20 40 (80 and 130 only on the word of the orchestrator); the HEAD_FLAGS of [L9]
#     with no --data-root, HEAD_LOOKAHEAD=4 (the Hub stream); MAX_HEADS=1 (an [L9] head peaks near 29.5 GB of the 32 GB of GPU 1).
#   bash make_run_bk.sh > logs/make_run_bk.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
S=$CF/box_train/$L9; D=$CF/box_train/$RUN; SRC=$CF/$L9/box_files_cf-513bc/run.env
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
line7=$(sed -n 7p "$SRC")
[[ "$line7" == FLAGS=\"*\" ]] || { echo "line 7 of $SRC is not FLAGS"; exit 2; }
f=${line7#FLAGS=\"}; f=${f%\"}
[ "$(grep -o -F -- "--run-name $L9" <<< "$f" | wc -l)" = 1 ] && [[ "$f" == *"--run-name $L9" ]] || { echo "FLAGS of [L9]: no single --run-name $L9 at the end"; exit 2; }
grep -q -- "--data-root" <<< "$f" && { echo "FLAGS of [L9] have --data-root"; exit 2; }
f="${f%--run-name $L9}--run-name $RUN"
mkdir -p "$D"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh} "$D/"
cmp -s "$S/score_one.sh" "$CF/$L9/box_files_cf-513bg/score_one.sh" && cmp -s "$S/follow_heads.sh" "$CF/$L9/box_files_cf-513bg/follow_heads.sh" \
  && cmp -s "$S/head_lookahead.py" "$CF/$L9/box_files_cf-513bg/head_lookahead.py" || { echo "the scripts of box_train/[L9] differ from box_files_cf-513bg"; exit 2; }
for x in run.sh supervise.sh stop_at.sh stop_next_save.sh train_lookahead.py; do cmp -s "$S/$x" "$CF/$L9/box_files_cf-513be/$x" || { echo "$x of box_train/[L9] differs from box_files_cf-513be"; exit 2; }; done
cat > "$D/run.env" << ENV
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, PR #527): [L9-Fixed] on cf-513bk (2 x RTX 5090). The FLAGS of [L9] (line 7 of the run.env
# of box_files_cf-513bc) with the run name of [L9-Fixed]. The code 756450d0: its --mup true is muP for the width and Depth-muP for the depth
# (Tensor Programs VI): each residual branch x sqrt(6/9) and the AdamW rate of each branch matrix x sqrt(6/9) at 9 layers on the base of 6.
# The Hub stream (no --data-root) with the token of [L9]. D2Z to 130k. Heads (train_head.py of 756450d0, D2Z 15k, the HEAD_FLAGS of [L9]
# with no --data-root) and 3 scores (the Timestral decode, contexts 32,768, 8,192 and 1,024) at 10k, 20k and 40k on GPU 1, one job at a time.
RUN=$RUN
FLAGS="$f"
TRAIN_ALLOC_CONF=expandable_segments:True
CODE=/workspace/cf513/code_756450d0
GIFT_EVAL=/workspace/gift-eval-data
HF_TOKEN_FILE=/root/.cf513_hf_token2
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOP_K=\${STOP_K:-130}
STOPS="\${STOPS:-10 20 40}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=1
HEAD_FLAGS="--covariates --schedule linear --steps 15000"
HEAD_LOOKAHEAD=4
HEAD_CODE=/workspace/cf513/code_756450d0
TRAIN_LOOKAHEAD=4
export NUMPY_MADVISE_HUGEPAGE=0
ENV
cat > "$D/score.env" << 'ENV'
# cf#513: the score code and the contexts of score_one.sh. The results go to eval/<k>k/<label>_<sha8 of SCORE_CODE>/.
# 2026-12-24 (run_box_bk_l9fixed_brief.md): score.py of 756450d0 with the Timestral decode (--decode timestral: the mean of the forecasts
# of x and -x, the cap [min - 1e4 s, max + 1e4 s], the floor 0 for a context with no negative value), as the scores of [L9] (df669ea0).
# load_backbone of 756450d0 reads the muP rule of the save (mup_of). The labels: ts for the context full (the window of the backbone,
# 32,768), ts_c<n> for --context <n>.
SCORE_CODE=/workspace/cf513/code_756450d0
DECODES="timestral"
DECODE_FLAG=1
CONTEXTS="full 8192 1024"
ENV
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env against the run.env of box_files_cf-513bc of [L9] (no comment lines):"; diff <(grep -v '^#' "$SRC") <(grep -v '^#' "$D/run.env") || true
echo "== score.env against that of box_files_cf-513bg (no comment lines):"; diff <(grep -v '^#' "$CF/$L9/box_files_cf-513bg/score.env") <(grep -v '^#' "$D/score.env") || true
echo "== make_run_bk: end"
