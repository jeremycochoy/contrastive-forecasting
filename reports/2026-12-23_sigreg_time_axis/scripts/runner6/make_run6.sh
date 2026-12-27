#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): the run folder of c144 on cf-528i, from the run folder of its base run,
# as make_run5.sh did for 3sphere1:
#   c144: box_run/<run 3b>/ (code 33e5df3d, the run 3b folder of cf-528c and cf-528d).
# The 7 scripts and score.env of the base folder: unchanged. run.env: the run.env of the base folder with
#   - RUN and FLAGS of reports/2026-12-23_sigreg_time_axis/scripts/rsphere_c144.env of commit ab2ef11d, with
#     --data-root /workspace/gift after --schedule linear (as in the base run),
#   - STOPS 10 20 40 60 80 and MAX_HEADS=2 (the values of the base run.env: the brief, 2 GPUs),
#   - a torch.compile cache of its own (TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/c144, the brief).
# It prints the diff of run.env and score.env against the base folder.
#   bash make_run6.sh c144 <dest folder>
set -euo pipefail
TAG=${1:?}; DEST=${2:?}
WT=/tmp/contrastive-forecasting-528; COMMIT=ab2ef11d
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
# one replacement of $2 by $3 in the FLAGS $1, or an error
rep1() { [ "$(grep -o -F -- " $2 " <<< " $1 " | wc -l)" = 1 ] || { echo "FLAGS: not one '$2'" >&2; exit 2; }; local s=" $1 "; s=${s/ $2 / $3 }; s=${s# }; printf %s "${s% }"; }
case $TAG in
  c144) BASE=/home/jupyter/cf_runs/cf-528/box_run/$R3B; ENVF=rsphere_c144.env; CODE=/workspace/code_33e5df3d
        NAME="RSphere λ=1/41 at c = 1.44 (run 3b with --residual-variance 1.44)" ;;
  *) echo "tag: c144"; exit 2 ;;
esac
T=$(mktemp -d)
git -C "$WT" show "$COMMIT:reports/2026-12-23_sigreg_time_axis/scripts/$ENVF" > "$T/pr.env"
RUN=$(src "$T/pr.env" RUN); F=$(src "$T/pr.env" FLAGS)
[ -n "$RUN" ] && [[ "$F" == *" --run-name $RUN" ]] || { echo "$ENVF: no RUN, or FLAGS do not end with --run-name RUN"; exit 2; }
F=$(rep1 "$F" "--schedule linear" "--schedule linear --data-root /workspace/gift")
WHAT="# cf#528 $NAME, 2026-12-26 (run_brief_c144.md): from scratch, seed 1, 80k steps, D2Z 80k, on cf-528i.
# FLAGS: reports/2026-12-23_sigreg_time_axis/scripts/$ENVF of commit $COMMIT with --data-root /workspace/gift (as the base
# run). The other lines: the run.env of the base run ($(basename "$(dirname "$BASE")")/<base run>/run.env), unchanged (STOPS 10 20 40 60 80,
# MAX_HEADS=2), and a torch.compile cache of its own. Code $CODE for the trainer, the heads and the scores."
BODY=$(printf 'RUN=%s\nFLAGS="%s"\n' "$RUN" "$F"; grep -v '^#' "$BASE/run.env" | grep -v -E '^(RUN|FLAGS|export TORCHINDUCTOR_CACHE_DIR)=')
D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
mkdir -p "$D"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh net_peers.py score.env; do
  cp -p "$BASE/$f" "$D/$f"
done
printf '%s\n%s\n%s\n%s\n' "$WHAT" "$BODY" "# A torch.compile cache of its own for each run (cf-528e, 2026-12-25 15:4x UTC: a shared cache gave a trainer the backward graph of another code)." \
  "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG" > "$D/run.env"
for want in "CODE=$CODE" "HEAD_CODE=$CODE" 'HF_TOKEN_FILE=' 'MAX_HEADS=2' 'TRAIN_LOOKAHEAD=' 'HEAD_LOOKAHEAD=' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'export HF_HUB_OFFLINE=1' 'export NUMPY_MADVISE_HUGEPAGE=0' 'STOP_K=${STOP_K:-80}' \
            'STOPS="${STOPS:-10 20 40 60 80}"' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"' \
            'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID' "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG"; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
grep -q -x -F "SCORE_CODE=$CODE" "$D/score.env" || { echo "score.env: no SCORE_CODE=$CODE"; exit 2; }
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN"; exit 2; }
[[ "$(src "$D/run.env" FLAGS)" == *" --run-name $RUN" ]] || { echo "run.env: FLAGS do not end with --run-name RUN"; exit 2; }
grep -q -F -- " --residual-variance 1.44 " <<< " $(src "$D/run.env" FLAGS) " || { echo "run.env: no --residual-variance 1.44"; exit 2; }
grep -q -F -- " --align-weight " <<< " $(src "$D/run.env" FLAGS) " && { echo "run.env: an --align-weight flag (the weights of run 3b stay)"; exit 2; }
grep -q -F -- " --data-root /workspace/gift " <<< " $(src "$D/run.env" FLAGS) " || { echo "run.env: no --data-root /workspace/gift"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env against $BASE/run.env (no comment lines):"
diff <(grep -v '^#' "$BASE/run.env") <(grep -v '^#' "$D/run.env") || true
echo "== the FLAGS, word by word, against the base FLAGS:"
diff <(src "$BASE/run.env" FLAGS | tr ' ' '\n') <(src "$D/run.env" FLAGS | tr ' ' '\n') || true
echo "== score.env against the base score.env:"
diff "$BASE/score.env" "$D/score.env" && echo "(the same)"
rm -rf "$T"
echo "$RUN"
