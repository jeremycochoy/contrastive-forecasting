#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md, the box cf-513au, 2x RTX 5090): the run folders of cf-513au in runner/box_au/runs/<run>/.
# make_runs_at.sh of box_at with these changes:
#   - [S64] and the runs of the shared head queue (head_claims/README.md: [E], [E+Lrep], [C] + L_rep, blue, orange): head folders as in
#     make_runs_at.sh (follow_heads.sh and score_one.sh of run C, head_lookahead.py, score.env, run.env with the HEAD_FLAGS of run C on
#     the local copy), copied to /workspace/cf513/<run>/ of the box. MAX_HEADS=2 (2 GPUs).
#   - [S128]: the trainer folder of cf-513ar (box_train/<S128>/, make_run_s128_ar.sh, flags_check PASS) with 2 changes in run.env:
#     the default GPU 0 (the brief: [S128] from step 0 on GPU 0) and MAX_HEADS=2. Its heads and scores run in the same folder (as the
#     trainers of cf-513ar). No copy to the box here: start_au.sh copies the folder at the start of the trainer.
#   bash make_runs_au.sh > logs/make_runs_au.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; D=$W/runs
BOX=root@159.48.242.3; PORT=51656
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
# cf#513 (run_box_au_small_brief.md): the score code and the contexts of score_one.sh on the box cf-513au. The results go to
# eval/<k>k/<label>_<sha8 of SCORE_CODE>/. The score code is the code of the trainer. The Timestral decode (--decode timestral); the
# labels: ts for the context full (the window of the backbone), ts_c<n> for --context <n>.
SCORE_CODE=/workspace/cf513/code_$sha
DECODES="timestral"
DECODE_FLAG=1
CONTEXTS="full 8192 1024"
EOT
  cat > "$R/run.env" <<EOT
$text
# The trainer: $src (code $sha). This folder holds the heads and the scores of the run on cf-513au (make_runs_au.sh).
RUN=$run
FLAGS="$flags"
CODE=/workspace/cf513/code_$sha
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): follow_heads.sh and score_one.sh export HF_TOKEN
# from it. They never print it.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}
# The GPU of a job: the dispatcher (jobs_au.sh of elisa) starts each head and each score with its own CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-1} CUDA_DEVICE_ORDER=PCI_BUS_ID
STOPS="\${STOPS:-$stops}"
HEAD_THREADS=3
SCORE_THREADS=4
# 2 GPUs: at most 2 heads at one time on the box (follow_heads.sh counts the heads of all runs).
MAX_HEADS=2
# The heads: those of run C, train_head.py --covariates, D2Z 15k, on the local copy (--data-root). The brief: "every head and
# trainer reads the local copy".
HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"; HEAD_LOOKAHEAD=
HEAD_CODE=/workspace/cf513/code_$sha
EOT
  echo "== $run: code $sha, stops $stops, files $(ls "$R" | paste -sd' ')"
}
make "$S64" "$CF/elisa_train/$S64/run.env" "20 40 60 80" "# cf#513, 2026-12-21: [S64] = the recipe of run C at width 64 (4 heads of 16), 3 + 3 layers, the latent sphere (trainer on elisa to
# 20k, then on cf-513ar to 80k). run_box_au_small_brief.md: the stops 80k, 60k, 40k and 20k here (10k is done on cf-513at)."
make "$E" "$CF/box_train/$E/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: [E] = [C] + the latent sphere (trainer on cf-513as). The shared head queue (head_claims/README.md):
# a stop of [E] here only when a GPU of cf-513au has no job and the stop has no claim."
make "$EL" "$CF/box_train/$EL/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: [E+Lrep] = [C] + L_rep + the latent sphere (trainer on cf-513as). The shared head queue
# (head_claims/README.md): a stop here only when a GPU of cf-513au has no job and the stop has no claim."
make "$REP" "$CF/box_train/$REP/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: [C] + L_rep (no sphere, code e2c14843). The shared head queue (head_claims/README.md): a stop here only
# when a GPU of cf-513au has no job and the stop has no claim."
make "$BLUE" "$CF/box_train/$BLUE/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: blue = run C with the loss of blue, the latent sphere (trainer on cf-513ar). The shared head queue
# (head_claims/README.md): a stop here only when a GPU of cf-513au has no job and the stop has no claim."
make "$ORANGE" "$CF/box_train/$ORANGE/run.env" "10 20 40 60 80" "# cf#513, 2026-12-21: orange = blue with matched negatives and no representation pair, the latent sphere (trainer on
# cf-513ar). The shared head queue (head_claims/README.md): a stop here only when a GPU of cf-513au has no job and the stop has no claim."
# [S128]: the trainer folder of cf-513ar with the GPU 0 and MAX_HEADS=2
R=$D/$S128; Sx=$CF/box_train/$S128
[ ! -e "$R" ] || { echo "$R exists"; exit 2; }
mkdir -p "$R"
cp -p "$Sx"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,train_lookahead.py,follow_heads.sh,head_lookahead.py,score_one.sh,score.env,oom_guard.sh} "$R/"
{ echo "# cf#513, 2026-12-21 (run_box_au_small_brief.md): [S128] from step 0 on GPU 0 of cf-513au. The folder of cf-513ar (box_train/<S128>/,"
  echo "# make_run_s128_ar.sh: the FLAGS of [S64] with --width 128 --heads 8, --latent-sphere true, --data-root /workspace/gift, code"
  echo "# f2c21236; flags_check PASS) with 2 changes: the default GPU 0, and MAX_HEADS=2 (2 GPUs). Its heads and scores run in this folder."
  sed -n '/^RUN=/,$p' "$Sx/run.env" | sed -e 's|^export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-2} |export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} |' \
    -e 's|^# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 2 (the trainer of this run, alone).|# The GPU of a job: a start with no CUDA_VISIBLE_DEVICES gets GPU 0 (the trainer of this run). The dispatcher starts each head and score with its own GPU.|' \
    -e 's|^MAX_HEADS=4$|MAX_HEADS=2|'; } > "$R/run.env"
grep -q '^export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} ' "$R/run.env" || { echo "run.env of S128: no GPU 0"; exit 2; }
grep -q '^MAX_HEADS=2$' "$R/run.env" || { echo "run.env of S128: no MAX_HEADS=2"; exit 2; }
echo "== $S128 (the trainer folder): files $(ls "$R" | paste -sd' ')"
echo "== run.env of S128 against the cf-513ar folder (only the header, the GPU and MAX_HEADS change):"
diff "$Sx/run.env" "$R/run.env" || true
for f in run.sh supervise.sh stop_at.sh stop_next_save.sh train_lookahead.py follow_heads.sh head_lookahead.py score_one.sh score.env oom_guard.sh; do
  cmp -s "$Sx/$f" "$R/$f" || { echo "$f differs from the cf-513ar folder"; exit 2; }
done
echo "== the 10 other files of the S128 folder = the cf-513ar folder (cmp)"
echo "== the scripts against those of the folder of [E] (cf-513as) and of [C] + L_rep (cf-513ar):"
md5sum "$T"/follow_heads.sh "$T"/score_one.sh "$CF/box_train/$REP/head_lookahead.py" "$D"/*/follow_heads.sh "$D"/*/score_one.sh "$D"/*/head_lookahead.py | awk '{print $1}' | sort | uniq -c
echo "== the head flags, the head code and the score code of each run.env:"
for R in "$D"/*/; do
  echo "$(basename "$R"): $(bash -c 'source "$1"; printf "%s | lookahead %s | code %s | MAX_HEADS %s" "$HEAD_FLAGS" "$HEAD_LOOKAHEAD" "$HEAD_CODE" "$MAX_HEADS"' _ "$R/run.env") | score $(bash -c 'source "$1"; printf "%s %s %s" "$SCORE_CODE" "$DECODES" "$CONTEXTS"' _ "$R/score.env")"
done
echo "== the copy to the box (not S128: start_au.sh copies it):"
for R in "$D"/*/; do
  run=$(basename "$R"); [ "$run" = "$S128" ] && continue
  timeout 120 ssh -n $O -p "$PORT" "$BOX" "mkdir -p /workspace/cf513/$run/logs /workspace/cf513/$run/heads /workspace/cf513/$run/checkpoints"
  timeout 300 rsync -a -e "ssh -p $PORT $O" "$R" "$BOX:/workspace/cf513/$run/" < /dev/null
  a=$(cd "$R" && md5sum run.env score.env follow_heads.sh score_one.sh head_lookahead.py | md5sum | cut -c1-32)
  b=$(timeout 120 ssh -n $O -p "$PORT" "$BOX" "cd /workspace/cf513/$run && md5sum run.env score.env follow_heads.sh score_one.sh head_lookahead.py | md5sum | cut -c1-32")
  [ "$a" = "$b" ] && echo "$run: box = elisa ($a)" || { echo "$run: box $b, elisa $a: MISMATCH"; exit 2; }
done
echo "== make_runs_au: end"
