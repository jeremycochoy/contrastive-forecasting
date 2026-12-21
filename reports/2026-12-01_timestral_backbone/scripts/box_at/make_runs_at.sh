#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md, the head box cf-513at, 2x RTX 5090): the run folders of the heads and the scores
# on the box, in runner/box_at/runs/<run>/, then a copy to /workspace/cf513/<run>/ of the box (no checkpoint: the seeder puts
# each save pair from S3). The box trains nothing. Each folder: follow_heads.sh, score_one.sh and head_lookahead.py of run C
# (md5 checked against the folder of [E] on cf-513as), score.env (the score code of the trainer: the Timestral decode at the
# contexts full, 8,192 and 1,024), and run.env with these fields for the heads and the scores:
#   - CODE and HEAD_CODE: /workspace/cf513/code_<sha8 of the code of the trainer> (f2c21236 for the sphere runs, e2c14843 for
#     [C] + L_rep);
#   - the HEAD_FLAGS of run C. HEAD_DATA=local (the default): --data-root /workspace/gift (the local copy). HEAD_DATA=hub (the
#     order of the orchestrator, 14:2x UTC: no idle GPU before the copy is READY): the same flags with no --data-root, the Hub
#     stream with 4 chunks in flight (head_lookahead.py: the batches stay the same). The local copy gives the same batches as
#     the Hub stream (head_batch_md5.py, the first 3 batches, on cf-513ar and on this box);
#   - MAX_HEADS=2 (2 GPUs), GIFT_EVAL, the token file of the box, the threads of run C;
#   - RUN and FLAGS (the flags of the trainer, for the record only).
#   bash make_runs_at.sh > logs/make_runs_at.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_at; D=$W/runs
BOX=root@207.32.164.220; PORT=40908
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
T=$CF/box_train/$E   # the template: the folder of [E] (cf-513as), whose scripts are those of run C
flags_of() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$1"; }
code_of() { local c; c=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$1"); c=${c##*/code_}; printf %s "${c:0:8}"; }
make() {  # run, the run.env of its trainer, the stops, the text of the header
  local run=$1 src=$2 stops=$3 text=$4 sha flags R=$D/$1
  sha=$(code_of "$src"); flags=$(flags_of "$src")
  [ -n "$sha" ] && [ -n "$flags" ] || { echo "no CODE or FLAGS in $src"; exit 2; }
  [[ "$flags" == *"--run-name $run" ]] || { echo "the FLAGS of $src do not end with --run-name $run"; exit 2; }
  mkdir -p "$R"
  cp -p "$T"/{follow_heads.sh,score_one.sh} "$R/"
  cp -p "$CF/box_train/$REP/head_lookahead.py" "$R/"
  cat > "$R/score.env" <<EOT
# cf#513 (run_box_at_heads_brief.md): the score code and the contexts of score_one.sh on the head box cf-513at. The results go
# to eval/<k>k/<label>_<sha8 of SCORE_CODE>/. The score code is the code of the trainer. The Timestral decode (--decode
# timestral); the labels: ts for the context full (the window of the backbone), ts_c<n> for --context <n>.
SCORE_CODE=/workspace/cf513/code_$sha
DECODES="timestral"
DECODE_FLAG=1
CONTEXTS="full 8192 1024"
EOT
  cat > "$R/run.env" <<EOT
$text
# The trainer: $src (code $sha). This box trains nothing: it runs the heads and the scores (make_runs_at.sh).
RUN=$run
FLAGS="$flags"
CODE=/workspace/cf513/code_$sha
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): follow_heads.sh and score_one.sh export HF_TOKEN
# from it. They never print it.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: the dispatcher (jobs_at.sh of elisa) starts each head and each score with its own CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOPS="\${STOPS:-$stops}"
HEAD_THREADS=3
SCORE_THREADS=4
# 2 GPUs: at most 2 heads at one time on the box (follow_heads.sh counts the heads of all runs).
MAX_HEADS=2
# The heads: those of run C, train_head.py --covariates, D2Z 15k. HEAD_DATA=local (the default): the local copy (--data-root).
# HEAD_DATA=hub: the Hub stream (no --data-root), 4 chunks in flight (head_lookahead.py); the batches stay the same.
if [ "\${HEAD_DATA:-local}" = hub ]; then
  HEAD_FLAGS="--covariates --schedule linear --steps 15000"; HEAD_LOOKAHEAD=4
else
  HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"; HEAD_LOOKAHEAD=
fi
HEAD_CODE=/workspace/cf513/code_$sha
EOT
  echo "== $run: code $sha, stops $stops, files $(ls "$R" | paste -sd' ')"
}
make "$REP" "$CF/box_train/$REP/run.env" "20" "# cf#513, 2026-12-21: [C] + L_rep (no sphere), the 20k stop only: the order of the orchestrator (14:2x UTC): the head box
# takes the 20k head of [C] + L_rep (its head on cf-513ar stopped at 14:03 UTC), then its 3 scores."
make "$E" "$CF/box_train/$E/run.env" "10 20 40 60" "# cf#513, 2026-12-21: [E] = [C] + the latent sphere (trainer on cf-513as). run_box_at_heads_brief.md: its stops 10k to 60k here."
make "$EL" "$CF/box_train/$EL/run.env" "10 20 40 60" "# cf#513, 2026-12-21: [E+Lrep] = [C] + L_rep + the latent sphere (trainer on cf-513as). run_box_at_heads_brief.md: its stops 10k to 60k here."
make "$S64" "$CF/elisa_train/$S64/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: [S64] = the recipe of run C at width 64 (4 heads of 16), 3 + 3 layers, the latent sphere (trainer on elisa).
# run_box_at_heads_brief.md: all 5 stops here (the elisa link is too slow for heads)."
make "$BLUE" "$CF/box_train/$BLUE/run.env" "10 20 40 60" "# cf#513, 2026-12-21: blue = run C with the loss of blue, the latent sphere (trainer on cf-513ar). run_box_at_heads_brief.md: its stops 10k to 60k here."
make "$ORANGE" "$CF/box_train/$ORANGE/run.env" "10 20 40 60" "# cf#513, 2026-12-21: orange = blue with matched negatives and no representation pair, the latent sphere (trainer on cf-513ar).
# run_box_at_heads_brief.md: its stops 10k to 60k here."
S128_ENV=$CF/elisa_train/$S128/run.env; [ -s "$S128_ENV" ] || S128_ENV=$CF/box_train/$S128/run.env   # elisa, or a box
if [ -s "$S128_ENV" ]; then
  make "$S128" "$S128_ENV" "10 20 40 60 80" "# cf#513, 2026-12-21: [S128] = the recipe of run C at width 128 (8 heads of 16), 3 + 3 layers, the latent sphere (trainer on cf-513ar
# GPU 2, the order of the orchestrator of about 18:1x UTC). run_box_at_heads_brief.md: all 5 stops here."
else
  echo "== $S128: no run.env in elisa_train or box_train yet: no folder"
fi
echo "== the scripts against those of the folder of [E] (cf-513as) and of [C] + L_rep (cf-513ar):"
md5sum "$T"/follow_heads.sh "$T"/score_one.sh "$CF/box_train/$REP/head_lookahead.py" "$D"/*/follow_heads.sh "$D"/*/score_one.sh "$D"/*/head_lookahead.py | awk '{print $1}' | sort | uniq -c
echo "== the head flags of each run.env (HEAD_DATA local, then hub):"
for R in "$D"/*/; do
  for hd in local hub; do echo "$(basename "$R") $hd: $(HEAD_DATA=$hd bash -c 'source "$1"; printf "%s | lookahead %s | code %s" "$HEAD_FLAGS" "$HEAD_LOOKAHEAD" "$HEAD_CODE"' _ "$R/run.env")"; done
done
echo "== the copy to the box:"
for R in "$D"/*/; do
  run=$(basename "$R")
  timeout 120 ssh -n $O -p "$PORT" "$BOX" "mkdir -p /workspace/cf513/$run/logs /workspace/cf513/$run/heads /workspace/cf513/$run/checkpoints"
  timeout 300 rsync -a -e "ssh -p $PORT $O" "$R" "$BOX:/workspace/cf513/$run/" < /dev/null
  a=$(cd "$R" && md5sum run.env score.env follow_heads.sh score_one.sh head_lookahead.py | md5sum | cut -c1-32)
  b=$(timeout 120 ssh -n $O -p "$PORT" "$BOX" "cd /workspace/cf513/$run && md5sum run.env score.env follow_heads.sh score_one.sh head_lookahead.py | md5sum | cut -c1-32")
  [ "$a" = "$b" ] && echo "$run: box = elisa ($a)" || { echo "$run: box $b, elisa $a: MISMATCH"; exit 2; }
done
echo "== make_runs_at: end"
