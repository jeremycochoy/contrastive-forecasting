#!/bin/bash
# cf#528 L_align 1 (run_brief_lalign1.md): the run folders of 3Sphere@1 and 3Clean@1 on cf-528h, from the run folders of
# their base runs:
#   3sphere1: box_run/<run 3b>/ (code 33e5df3d, the run 3b folder of cf-528c and cf-528d).
#   3clean1:  box_run4g/<3Clean>/ (code 0ba21599, the 3Clean folder of cf-528g. The tree md5 of 0ba21599 = 6ca9d28a = dafe30ac).
# The 7 scripts and score.env of the base folder: unchanged. run.env: the run.env of the base folder with
#   - RUN and FLAGS of reports/2026-12-23_sigreg_time_axis/scripts/run3sphere_lalign1.env (or run3clean_lalign1.env) of commit
#     dafe30ac, with --data-root /workspace/gift after --schedule linear (as in the base runs),
#   - STOPS 10 20 40 80 (the brief), MAX_HEADS=4 (4 GPUs),
#   - a torch.compile cache of its own (TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/<tag>, as cf-528e and cf-528g).
# It prints the diff of run.env and score.env against the base folder.
#   bash make_run5.sh <tag: 3sphere1|3clean1> <dest folder>
set -euo pipefail
TAG=${1:?}; DEST=${2:?}
WT=/tmp/contrastive-forecasting-528; COMMIT=dafe30ac
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
R3C=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
# one replacement of $2 by $3 in the FLAGS $1, or an error
rep1() { [ "$(grep -o -F -- " $2 " <<< " $1 " | wc -l)" = 1 ] || { echo "FLAGS: not one '$2'" >&2; exit 2; }; local s=" $1 "; s=${s/ $2 / $3 }; s=${s# }; printf %s "${s% }"; }
case $TAG in
  3sphere1) BASE=/home/jupyter/cf_runs/cf-528/box_run/$R3B; ENVF=run3sphere_lalign1.env; CODE=/workspace/code_33e5df3d
            NAME="3Sphere@1 (run 3b at L_align 1)" ;;
  3clean1)  BASE=/home/jupyter/cf_runs/cf-528/box_run4g/$R3C; ENVF=run3clean_lalign1.env; CODE=/workspace/code_0ba21599
            NAME="3Clean@1 (3Clean at L_align 1)" ;;
  *) echo "tag: 3sphere1 or 3clean1"; exit 2 ;;
esac
T=$(mktemp -d)
git -C "$WT" show "$COMMIT:reports/2026-12-23_sigreg_time_axis/scripts/$ENVF" > "$T/pr.env"
RUN=$(src "$T/pr.env" RUN); F=$(src "$T/pr.env" FLAGS)
[ -n "$RUN" ] && [[ "$F" == *" --run-name $RUN" ]] || { echo "$ENVF: no RUN, or FLAGS do not end with --run-name RUN"; exit 2; }
F=$(rep1 "$F" "--schedule linear" "--schedule linear --data-root /workspace/gift")
WHAT="# cf#528 $NAME, 2026-12-26 (run_brief_lalign1.md): from scratch, seed 1, 80k steps, D2Z 80k, on cf-528h.
# FLAGS: reports/2026-12-23_sigreg_time_axis/scripts/$ENVF of commit $COMMIT with --data-root /workspace/gift (as the base
# run). The other lines: the run.env of the base run ($(basename "$(dirname "$BASE")")/<base run>/run.env), with STOPS 10 20 40 80 (the
# brief), MAX_HEADS=4 (4 GPUs) and a torch.compile cache of its own. Code $CODE for the trainer, the heads and the scores."
BODY=$(printf 'RUN=%s\nFLAGS="%s"\n' "$RUN" "$F"; grep -v '^#' "$BASE/run.env" | grep -v -E '^(RUN|FLAGS|export TORCHINDUCTOR_CACHE_DIR)=' \
  | sed -E -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=4/' -e 's/^STOPS=.*$/STOPS="${STOPS:-10 20 40 80}"/')
D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
mkdir -p "$D"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh net_peers.py score.env; do
  cp -p "$BASE/$f" "$D/$f"
done
printf '%s\n%s\n%s\n%s\n' "$WHAT" "$BODY" "# A torch.compile cache of its own for each run (cf-528e, 2026-12-25 15:4x UTC: a shared cache gave a trainer the backward graph of another code)." \
  "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG" > "$D/run.env"
for want in "CODE=$CODE" "HEAD_CODE=$CODE" 'HF_TOKEN_FILE=' 'MAX_HEADS=4' 'TRAIN_LOOKAHEAD=' 'HEAD_LOOKAHEAD=' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'export HF_HUB_OFFLINE=1' 'export NUMPY_MADVISE_HUGEPAGE=0' 'STOP_K=${STOP_K:-80}' \
            'STOPS="${STOPS:-10 20 40 80}"' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"' \
            'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID' "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG"; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
grep -q -x -F "SCORE_CODE=$CODE" "$D/score.env" || { echo "score.env: no SCORE_CODE=$CODE"; exit 2; }
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN"; exit 2; }
[[ "$(src "$D/run.env" FLAGS)" == *" --run-name $RUN" ]] || { echo "run.env: FLAGS do not end with --run-name RUN"; exit 2; }
grep -q -F -- " --align-weight 0.25 " <<< " $(src "$D/run.env" FLAGS) " || { echo "run.env: no --align-weight 0.25"; exit 2; }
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
