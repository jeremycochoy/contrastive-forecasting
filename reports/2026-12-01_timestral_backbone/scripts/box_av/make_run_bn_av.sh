#!/bin/bash
# cf#513, 2026-12-22 (the order of the user via the orchestrator, about 12:00 UTC): the run folder of the third trainer of cf-513av under
# $CF/box_train/: blue with the sphere and no representation pair,
#   timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ([BN] in the runner logs), GPU 3.
# The order: "add a third trainer on cf-513av now, on GPU 3, on the Hub stream like [F]. Run: blue with the sphere and no
# representation pair [...] Code: f2c21236, the code of blue with the sphere [...] FLAGS: exactly those of blue with the sphere, plus
# --representation-pair false and the new --run-name. The source of the blue FLAGS is .../box_archive/cf-513ar_2026-12-21/cf513/
# timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k/run.env [...] Heads and 3 scores at 10k, 20k,
# 40k and 80k, on GPU 2."
# The FLAGS: those of the source with --representation-pair false after --tau 2.5 (the place of the flag in the FLAGS of orange with
# the sphere), the new --run-name, and no --data-root (the Hub stream, as [F]). The other lines: the source run.env with GPU 3,
# STOPS 10 20 40 80, TRAIN_LOOKAHEAD=4 (the Hub stream, as [F]); the allocator expandable_segments:True of blue with the sphere.
# supervise.sh, stop_at.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py, score_one.sh, stop_next_save.sh, run.sh and
# score.env: those of the elisa run folder of blue with the sphere (box_train/), whose run.env has the same text as the source.
#   bash make_run_bn_av.sh > logs/make_run_bn_av.log 2>&1
set -euo pipefail
CF=${CF:-/home/jupyter/cf_runs/cf-513}; W=$CF/runner/box_av
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
SRC=$CF/box_archive/cf-513ar_2026-12-21/cf513/$BS/run.env
S=$CF/box_train/$BS; D=$CF/box_train/$BN
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
cmp -s <(grep -v '^#' "$SRC") <(grep -v '^#' "$S/run.env") || { echo "the run.env of $S differs from the source (no comment lines)"; exit 2; }
src() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }
f=$(src "$SRC" FLAGS)
for want in " --tau 2.5 " " --data-root /workspace/gift " "--run-name $BS"; do
  [ "$(grep -o -F -- "$want" <<< "$f" | wc -l)" = 1 ] || { echo "the source FLAGS have not one '$want'"; exit 2; }
done
grep -q -- "--representation-pair" <<< "$f" && { echo "the source FLAGS have --representation-pair"; exit 2; }
f="${f/ --tau 2.5 / --tau 2.5 --representation-pair false }"; f="${f/ --data-root \/workspace\/gift / }"; f="${f/--run-name $BS/--run-name $BN}"
[[ "$f" == *"--run-name $BN" ]] || { echo "the run name is not at the end: $f"; exit 2; }
mkdir -p "$D"
cp -p "$S"/{supervise.sh,stop_at.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh,stop_next_save.sh,run.sh,score.env} "$D/"
[ "$(grep -c 'PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF' "$D/run.sh")" = 1 ] || { echo "run.sh: no allocator line"; exit 2; }
grep -q '^SCORE_CODE=/workspace/cf513/code_f2c21236$' "$D/score.env" || { echo "score.env: no SCORE_CODE code_f2c21236"; exit 2; }
{
cat <<EOT
# cf#513, 2026-12-22: the order of the user via the orchestrator (about 12:00 UTC): "add a third trainer on cf-513av now, on GPU 3, on
# the Hub stream like [F]. Run: blue with the sphere and no representation pair [...] Code: f2c21236 [...] FLAGS: exactly those of blue
# with the sphere, plus --representation-pair false and the new --run-name." The source of the FLAGS: the run.env of $BS
# on cf-513ar (box_archive/cf-513ar_2026-12-21). No --data-root: the Hub stream (the same draws as the local copy), as [F].
# Heads and 3 scores at 10k, 20k, 40k and 80k (score.env: contexts 32,768, 8,192 and 1,024, the Timestral decode).
RUN=$BN
FLAGS="$f"
EOT
grep -v '^#' "$SRC" | grep -v -E '^(RUN|FLAGS)=' \
  | sed -e 's/^export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3} /' \
        -e 's/^STOPS="${STOPS:-10 20 40 60 80}"$/STOPS="${STOPS:-10 20 40 80}"/' \
        -e 's/^TRAIN_LOOKAHEAD=$/TRAIN_LOOKAHEAD=4/'
} > "$D/run.env"
for want in 'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3} CUDA_DEVICE_ORDER=PCI_BUS_ID' 'STOPS="${STOPS:-10 20 40 80}"' 'TRAIN_LOOKAHEAD=4' \
            'TRAIN_ALLOC_CONF=expandable_segments:True' 'CODE=/workspace/cf513/code_f2c21236' 'HEAD_CODE=/workspace/cf513/code_f2c21236' \
            'export NUMPY_MADVISE_HUGEPAGE=0' 'HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"'; do
  grep -q -x -F -- "$want" "$D/run.env" || { echo "run.env: no line '$want'"; exit 2; }
done
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== run.env of $BN against the source run.env of $BS (no comment lines):"
diff <(grep -v '^#' "$SRC") <(grep -v '^#' "$D/run.env") || true
echo "== the FLAGS check: $BN against $BS (the source)"
python3 "$W/flags_check.py" "$SRC" "$D/run.env" --representation-pair --data-root
echo "== make_run_bn_av: end"
