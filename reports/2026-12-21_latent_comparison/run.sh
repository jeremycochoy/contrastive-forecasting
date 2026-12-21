#!/usr/bin/env bash
# Issue #525 end to end: the saves, the latents of the 5 models, the measures, the figures.
#
#   run.sh            97 configurations, at most 256 rows each, L_align + L_rep at step 80k (REP_STEP to change it).
#                     The latents go to $RUN/latents, the JSON files to results/, the figures to plots/.
#   run.sh --smoke    2 configurations and 16 windows, L_align + L_rep at step 60k. Everything goes to $RUN/smoke.
#
# The extraction runs on the GPU $GPU (default: the GPU with the most free memory). On elisa, a job of less than
# 15 minutes and 2,000 MiB needs no booking, only room (Tonk concept gpu-booking). The measured cost with 3 models:
# the 12,243 windows in 313 s, 1,560 MiB in nvidia-smi. The measures and the figures run on the CPU: with 3 models,
# 15 minutes before the 5 probes, and the probes of one model and one label up to 7 minutes (the C search of the
# linear SVM), thus about 1.5 hours with 5 models.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=/home/jupyter/cf_runs/cf-525
PY=/usr/bin/python3
CODE=$RUN/code/timestral_repro_24afa22
export PYTHONPATH=$CODE:/home/jupyter/research_runs/timestral_official/timestral/src
export GIFT_EVAL=${GIFT_EVAL:-/home/jupyter/workspaces/gift-eval-data}
# 2 BLAS threads on a loaded machine made an SVD of 256 x 256 values 100 times slower than 1 thread.
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

if [ "${1:-}" = --smoke ]; then
  STEP=60k LATENTS=$RUN/smoke/latents RESULTS=$RUN/smoke/results PLOTS=$RUN/smoke/plots
  SAMPLE=(--configs '^(m4_weekly|solar/H)/short$' --rows 8)
else
  STEP=${REP_STEP:-80k} LATENTS=$RUN/latents RESULTS=$HERE/results PLOTS=$HERE/plots
  SAMPLE=()
fi

# The code of the Timestral run (timestral-reproduction 24afa22), once. Never a checkout in that clone.
if [ ! -d "$CODE/timestral_repro" ]; then
  mkdir -p "$CODE"
  git -C /home/jupyter/timestral-reproduction archive 24afa22 timestral_repro | tar -x -C "$CODE"
fi

# fetch <run> <end of the file name>: the save of a cf run of #513 from S3, once, through a temporary file. A resumed
# run adds _r2 to the names of its saves (models.SAVE_ENDS).
fetch() {
  local name=${1}${2}.pth
  [ -s "$RUN/ckpt/$name" ] && return
  mkdir -p "$RUN/ckpt"
  aws --profile claude-code-ec2 s3 cp --only-show-errors \
    "s3://model.artifacts/manual/cf_runs/cf-513/$1/ckpt/$name" "$RUN/ckpt/$name.tmp"
  mv "$RUN/ckpt/$name.tmp" "$RUN/ckpt/$name"
}
fetch timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k _r2_80k
fetch timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k "_r2_$STEP"
fetch timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k _80k

FREE=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
GPU=${GPU:-${FREE%%,*}}
echo "GPU $GPU, L_align + L_rep at step $STEP"
CUDA_VISIBLE_DEVICES=$GPU $PY "$HERE/scripts/extract.py" --out "$LATENTS" --rep-step "$STEP" "${SAMPLE[@]}"
CUDA_VISIBLE_DEVICES= $PY "$HERE/scripts/analyse.py" --latents "$LATENTS" --out "$RESULTS"
CUDA_VISIBLE_DEVICES= $PY "$HERE/scripts/plots.py" --latents "$LATENTS" --results "$RESULTS" --out "$PLOTS"
