#!/bin/bash
# cf#513, 2026-12-21 (the order of the orchestrator, about 13:5x UTC: "the new runs train with the latent sphere"): the elisa
# run folder of a sphere run (TAG S64S or S128S): the FLAGS of the run of the same size with no sphere (S64 or S128) with
# --latent-sphere true and the new --run-name, from step 0, on the code folder of the reviewed sphere commit (for the
# trainer, the heads and the scores). The run scripts: those of the run with no sphere (the scripts of run C, the timer of
# data_wait.py, the memory log of the heads). Then the checks: a and 2 and the parameters (args_check_sphere.py), 4
# (stream_check.py), and on GPU 0 when it is idle: 3 (the GPU tests of the commit, gpu_tests_small.sh), b and c
# (sphere_check.py).
#   bash make_run_sphere.sh S64S|S128S <code folder of the sphere commit> > logs/make_run_<TAG>.log 2>&1
set -euo pipefail
TAG=${1:?}; NEW=${2:?}; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
case $TAG in S64S|S128S) ;; *) echo "give S64S or S128S"; exit 2;; esac
B=$CF/elisa_train/$(TAG=$BASE; source "$W/small_env.sh"; echo "$RUN")
[ -e "$NEW/train.py" ] || { echo "no code folder $NEW"; exit 2; }
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$B/run.env")
if grep -q -- "--latent-sphere" <<< "$flags"; then echo "the run with no sphere has --latent-sphere"; exit 2; fi
flags="${flags% --run-name *} --latent-sphere true --run-name $RUN"
grep -q -- "--latent-sphere true --run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end as planned"; exit 2; }
SHA=$(git -C "$NEW" rev-parse HEAD)
mkdir -p "$D/logs" "$D/checkpoints" "$D/heads" "$D/eval" "$D/results"
cp -p "$B"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,follow_heads.sh,train_lookahead.py,data_wait.py,head_lookahead.py,head_memlog.py,score_one.sh} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-21: the order of the user (about 13:5x UTC, through the orchestrator): the new runs train with the latent
# sphere. The FLAGS: those of $(basename "$B") ($BASE: the recipe of run C at width $WIDTH, $HEADS heads of 16, 3 + 3
# layers) with --latent-sphere true and the new --run-name, from step 0. Code: the reviewed sphere commit ${SHA:0:8}
# (train, heads, scores). No --data-root: the Hub stream. Elisa GPU 0 only (GPU 1: the Timestral orchestrator). The stops
# 10 20 40 60 80; after the trainer, on GPU 0: the 80k head first, then 10k, 20k, 40k, 60k; each head D2Z 15k (256 rows of
# 32,768 values), then the 3 scores of score.env.
RUN=$RUN
FLAGS="$flags"
CODE=$NEW
GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
# The read token of the Hub on elisa (mode 600, not in the repository): run.sh, follow_heads.sh and score_one.sh export
# HF_TOKEN from it. They never print it.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-$CF/../cf-482/secrets/hf_token_agent.txt}
# Elisa GPU 0 only. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
# The allocator of PyTorch takes expandable segments: the flags and the math stay those of the run. The trainer, the heads
# and the scores read this file.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-80 10 20 40 60}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=1
# The heads: train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), as run C with no --data-root: the Hub
# stream, with 4 chunks in flight (head_lookahead.py: the batches stay the same). The head reads the window and the patch of
# the save.
HEAD_FLAGS="--covariates --schedule linear --steps 15000"
HEAD_LOOKAHEAD=4
HEAD_CODE=$NEW
# The trainer reads the Hub: train_lookahead.py with 4 chunks in flight (the batches stay the same).
TRAIN_LOOKAHEAD=4
EOT
sed "s#^SCORE_CODE=.*#SCORE_CODE=$NEW#" "$B/score.env" > "$D/score.env"
grep -q "^SCORE_CODE=$NEW\$" "$D/score.env" || { echo "no SCORE_CODE $NEW in score.env"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== the code: $NEW (git $SHA)"
echo "== checks a and 2, the parameters (args_check_sphere.py, the CPU of elisa)"
(cd "$NEW" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 "$W/args_check_sphere.py" "$NEW" "$B/run.env" "$D/run.env" \
  3 3 "$WIDTH" "$HEADS")
echo "== check 4: the revision of the Hub stream (stream_check.py of w32k_c_rep1c, data.py of the commit)"
bash -c 'source "$1"; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
  dev=$(ip route show default | awk "{print \$5; exit}")
  echo "$(date -u +%FT%TZ) stream_check: the default route of elisa: $dev, $(cat /sys/class/net/$dev/speed) Mb/s"
  CUDA_VISIBLE_DEVICES= python3 /home/jupyter/cf_runs/cf-513/w32k_c_rep1c/stream_check.py "$CODE"' _ "$D/run.env"
if [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; then
  echo "== GPU 0 is not idle: no GPU check now (run checks 3, b and c later)"; exit 0
fi
echo "== check 3: the GPU tests of the commit on GPU 0 (gpu_tests_small.sh)"
bash "$W/gpu_tests_small.sh" "$NEW"
echo "== checks b and c: the latent sphere on GPU 0 (sphere_check.py, a batch of 8 rows of 32,768 values)"
(cd "$D" && source "$D/run.env" && python3 "$W/sphere_check.py" "$NEW" "$D/run.env" --device cuda)
