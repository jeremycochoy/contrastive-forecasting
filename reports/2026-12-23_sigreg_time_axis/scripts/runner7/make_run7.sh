#!/bin/bash
# cf#528 λ=1/10 (run_brief_lambda10.md, "The run folder"): the run folder of lambda10 on cf-528j, from the run folder of run 3b, as
# make_run6.sh of runner6 did for c144:
#   base: /home/jupyter/cf_runs/cf-528/box_run/<run 3b>/ (code 33e5df3d, the run 3b folder of cf-528c and cf-528d).
# The 7 scripts and score.env of the base folder: unchanged (score.env: SCORE_CODE=/workspace/code_33e5df3d, the plain tree of
# 33e5df3d; score.py is the same file in the run tree). run.env: the run.env of the base folder with
#   - RUN and FLAGS of reports/2026-12-23_sigreg_time_axis/scripts/rsphere_lambda10.env of commit 95250ecc, unchanged: no
#     --data-root (the brief: "No local copy: no --data-root, no copy of GiftEvalPretrain, no HF_HUB_OFFLINE"),
#   - CODE and HEAD_CODE /workspace/code_33e5df3d_cdn (33e5df3d with scripts/cdn_fetch_33e5df3d.patch of 67d64ca2: the stream reads
#     each file from its signed CDN address),
#   - HEAD_FLAGS of run 3b without --data-root /workspace/gift (the heads read the Hub stream too),
#   - no line export HF_HUB_OFFLINE=1, and a new line export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 (no token: HF_TOKEN_FILE= stays
#     empty, thus run.sh, follow_heads.sh and score_one.sh unset HF_TOKEN and HUGGING_FACE_HUB_TOKEN),
#   - STOPS 10 20 40 60 80 and MAX_HEADS=2 (the lines of run 3b; jobs7.py starts one head at a time),
#   - a torch.compile cache of its own (TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda10, the brief),
#   - HEAD_LOOKAHEAD and TRAIN_LOOKAHEAD: empty (the lines of run 3b), or (the decision of the orchestrator after the stream
#     measurements) HEAD_LA=<chunks>: HEAD_LOOKAHEAD=<chunks> (follow_heads.sh runs train_head.py through head_lookahead.py), and
#     TRAIN_LA=<chunks>: TRAIN_LOOKAHEAD=<chunks> (run.sh runs train.py through train_lookahead.py, d70738ca of cf#513, which
#     imports deepen of head_lookahead.py). head_lookahead.py: LA_FILE (default: the file of cf-513s, md5 282b0955; option C of
#     runner7: run_files/head_lookahead.py, the same with reads in pieces of 1 MB). <chunks> chunks in flight for each large
#     family, 32 read threads: the same batches.
# It prints the diff of run.env and score.env against the base folder.
#   [HEAD_LA=4] [TRAIN_LA=4] [LA_FILE=<head_lookahead.py>] bash make_run7.sh lambda10 <dest folder>
set -euo pipefail
TAG=${1:?}; DEST=${2:?}
WT=/tmp/contrastive-forecasting-528; COMMIT=95250ecc
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
LA_SRC=${LA_FILE:-/home/jupyter/cf_runs/cf-513/timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth/box_cf-513s/head_lookahead.py}
TLA_SRC=/home/jupyter/cf_runs/cf-528/runner7/run_files/train_lookahead.py   # train_lookahead.py of cf#513 (md5 d70738ca), unchanged
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
case $TAG in
  lambda10) BASE=/home/jupyter/cf_runs/cf-528/box_run/$R3B; ENVF=rsphere_lambda10.env; CODE=/workspace/code_33e5df3d_cdn
            NAME="RSphere λ=1/10 (run 3b with --align-weight 2.25, on the Hub stream)" ;;
  *) echo "tag: lambda10"; exit 2 ;;
esac
HEAD_LA=${HEAD_LA:-}; TRAIN_LA=${TRAIN_LA:-}
T=$(mktemp -d)
git -C "$WT" show "$COMMIT:reports/2026-12-23_sigreg_time_axis/scripts/$ENVF" > "$T/pr.env"
RUN=$(src "$T/pr.env" RUN); F=$(src "$T/pr.env" FLAGS)
[ -n "$RUN" ] && [[ "$F" == *" --run-name $RUN" ]] || { echo "$ENVF: no RUN, or FLAGS do not end with --run-name RUN"; exit 2; }
WHAT="# cf#528 $NAME, 2026-12-27 (run_brief_lambda10.md): from scratch, seed 1, 80k steps, D2Z 80k, on cf-528j (1 x RTX 5090, spot).
# FLAGS: reports/2026-12-23_sigreg_time_axis/scripts/$ENVF of commit $COMMIT, unchanged (no --data-root: the Hub stream, no token).
# The other lines: the run.env of the base run (box_run/<run 3b>/run.env), with CODE and HEAD_CODE $CODE (33e5df3d with the CDN
# patch of 67d64ca2), HEAD_FLAGS without --data-root, no HF_HUB_OFFLINE, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HEAD_LOOKAHEAD=${HEAD_LA},
# TRAIN_LOOKAHEAD=${TRAIN_LA}$([ -n "$HEAD_LA$TRAIN_LA" ] && echo " (head_lookahead.py md5 $(md5sum "$LA_SRC" | cut -c1-8))"), and a torch.compile cache of its own. The scores: score.env of the base run, unchanged (code /workspace/code_33e5df3d)."
BODY=$(printf 'RUN=%s\nFLAGS="%s"\n' "$RUN" "$F"
  grep -v '^#' "$BASE/run.env" | grep -v -E '^(RUN|FLAGS|export TORCHINDUCTOR_CACHE_DIR)=' | grep -v -x -F 'export HF_HUB_OFFLINE=1' \
    | sed -E "s#^CODE=.*#CODE=$CODE#; s#^HEAD_CODE=.*#HEAD_CODE=$CODE#; s#^HEAD_LOOKAHEAD=.*#HEAD_LOOKAHEAD=$HEAD_LA#; s#^TRAIN_LOOKAHEAD=.*#TRAIN_LOOKAHEAD=$TRAIN_LA#" \
    | sed -E 's#^HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"$#HEAD_FLAGS="--covariates --schedule linear --steps 15000"#')
D=$DEST/$RUN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
mkdir -p "$D"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh net_peers.py score.env; do
  cp -p "$BASE/$f" "$D/$f"
done
[ -z "$HEAD_LA$TRAIN_LA" ] || cp -p "$LA_SRC" "$D/head_lookahead.py"
[ -z "$TRAIN_LA" ] || cp -p "$TLA_SRC" "$D/train_lookahead.py"
printf '%s\n%s\n%s\n%s\n%s\n%s\n' "$WHAT" "$BODY" \
  "# No token for the stream (run_brief_lambda10.md; card #520: a request with no token gets no egress warning)." \
  "export HF_HUB_DISABLE_IMPLICIT_TOKEN=1" \
  "# A torch.compile cache of its own for each run (cf-528e, 2026-12-25 15:4x UTC: a shared cache gave a trainer the backward graph of another code)." \
  "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG" > "$D/run.env"
for want in "CODE=$CODE" "HEAD_CODE=$CODE" 'HF_TOKEN_FILE=' 'MAX_HEADS=2' "TRAIN_LOOKAHEAD=$TRAIN_LA" "HEAD_LOOKAHEAD=$HEAD_LA" \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'export NUMPY_MADVISE_HUGEPAGE=0' 'STOP_K=${STOP_K:-80}' \
            'STOPS="${STOPS:-10 20 40 60 80}"' 'HEAD_FLAGS="--covariates --schedule linear --steps 15000"' \
            'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID' 'export HF_HUB_DISABLE_IMPLICIT_TOKEN=1' \
            "export TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG" 'GIFT_EVAL=/workspace/gift-eval-data'; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
grep -v '^#' "$D/run.env" | grep -q -E 'HF_HUB_OFFLINE|data-root|HF_TOKEN_FILE=.' && { echo "run.env: HF_HUB_OFFLINE, --data-root or a token file: $(grep -v '^#' "$D/run.env" | grep -E 'HF_HUB_OFFLINE|data-root|HF_TOKEN_FILE=.')"; exit 2; }
grep -q -x -F "SCORE_CODE=/workspace/code_33e5df3d" "$D/score.env" || { echo "score.env: no SCORE_CODE=/workspace/code_33e5df3d"; exit 2; }
[ "$(src "$D/run.env" RUN)" = "$RUN" ] || { echo "run.env: RUN"; exit 2; }
[ "$(src "$D/run.env" FLAGS)" = "$F" ] || { echo "run.env: FLAGS are not those of $ENVF"; exit 2; }
grep -q -F -- " --align-weight 2.25 " <<< " $(src "$D/run.env" FLAGS) " || { echo "run.env: no --align-weight 2.25"; exit 2; }
[ -z "$HEAD_LA$TRAIN_LA" ] || [ -s "$D/head_lookahead.py" ] || { echo "no head_lookahead.py"; exit 2; }
[ -z "$TRAIN_LA" ] || [ "$(md5sum < "$D/train_lookahead.py" | cut -c1-32)" = d70738cac47e028f11f2114e563b1485 ] || { echo "train_lookahead.py is not d70738ca"; exit 2; }
[ -z "$HEAD_LA$TRAIN_LA" ] || echo "== head_lookahead.py md5 $(md5sum < "$D/head_lookahead.py" | cut -c1-32); train_lookahead.py md5 $(md5sum < "$D/train_lookahead.py" 2> /dev/null | cut -c1-32)"
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env against $BASE/run.env (no comment lines):"
diff <(grep -v '^#' "$BASE/run.env") <(grep -v '^#' "$D/run.env") || true
echo "== the FLAGS, word by word, against the base FLAGS:"
diff <(src "$BASE/run.env" FLAGS | tr ' ' '\n') <(src "$D/run.env" FLAGS | tr ' ' '\n') || true
echo "== score.env against the base score.env:"
diff "$BASE/score.env" "$D/score.env" && echo "(the same)"
for f in run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh net_peers.py; do cmp -s "$BASE/$f" "$D/$f" || { echo "$f differs"; exit 2; }; done
echo "== the 7 scripts: the same as the base folder"
rm -rf "$T"
echo "$RUN"
