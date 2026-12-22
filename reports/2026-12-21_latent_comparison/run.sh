#!/usr/bin/env bash
# Issue #525 end to end: the saves, the latents of the 5 models, the measures, the figures.
#
#   run.sh            97 configurations, at most 256 rows each, L_align + L_rep at step 80k (REP_STEP to change it).
#                     The latents go to $LATENTS (default $RUN/latents_<step>_v2: v2 has the Timestral latent at the
#                     norm of the time attention of block 8), the JSON files to results/, the figures to plots/. A
#                     latents folder that exists is complete (extract.py writes it in one step): then the run starts at
#                     the measures. Give a new LATENTS after a change of the extraction.
#   PARTS="similarity rotation" run.sh
#                     only these parts of analyse.py (default: quality similarity rotation baseline held_out_seeds).
#                     The JSON files of the other parts stay in results/. They must come from the same latents:
#                     analyse.py reads meta.json.
#   run.sh --smoke    2 configurations and 16 windows, L_align + L_rep at step 60k. Everything goes to the new folder
#                     $SMOKE (default: $RUN/smoke_<date>_<time>).
#
# The stages and their times on a loaded elisa, from round 5 (before the new Timestral latent and the drop of the 65
# windows with no observed value). The measures and the figures run on the CPU, about 110 minutes in all.
#   extraction      330 s on the GPU $GPU (default: the GPU with the most free memory), 883 MiB at the peak of torch.
#   quality         the 25 probes in JOBS processes: 1,100 s of CPU for one model, 520 s of it for the dataset label.
#   similarity      250 s.
#   rotation        the 200 rotation fits in one process: 740 s, most of it for the folds of the ridge alpha.
#   baseline        35 s.
#   held_out_seeds  the 60 fits in JOBS processes: 59 minutes at a load of 90 on 32 cores.
#   figures         40 s.
# On elisa, a GPU job of less than 15 minutes and 2,000 MiB needs no booking, only room (Tonk concept gpu-booking).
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
  SMOKE=${SMOKE:-$RUN/smoke_$(date +%Y%m%d_%H%M%S)}
  if [ -e "$SMOKE" ]; then
    echo "$SMOKE exists: give a new SMOKE folder" >&2
    exit 1
  fi
  STEP=60k LATENTS=$SMOKE/latents RESULTS=$SMOKE/results PLOTS=$SMOKE/plots
  SAMPLE=(--configs '^(m4_weekly|solar/H)/short$' --rows 8)
else
  STEP=${REP_STEP:-80k} LATENTS=${LATENTS:-$RUN/latents_${REP_STEP:-80k}_v2} RESULTS=$HERE/results PLOTS=$HERE/plots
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

if [ -d "$LATENTS" ]; then
  echo "latents: $LATENTS exists, no extraction"
else
  fetch timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k _r2_80k
  fetch timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k "_r2_$STEP"
  fetch timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k _80k
  FREE=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  GPU=${GPU:-${FREE%%,*}}
  echo "GPU $GPU, L_align + L_rep at step $STEP -> $LATENTS"
  CUDA_VISIBLE_DEVICES=$GPU $PY "$HERE/scripts/extract.py" --out "$LATENTS" --rep-step "$STEP" "${SAMPLE[@]}"
fi
read -ra PART_LIST <<< "${PARTS:-quality similarity rotation baseline held_out_seeds}"
CUDA_VISIBLE_DEVICES= $PY "$HERE/scripts/analyse.py" --latents "$LATENTS" --out "$RESULTS" --jobs "${JOBS:-5}" \
  --parts "${PART_LIST[@]}"
CUDA_VISIBLE_DEVICES= $PY "$HERE/scripts/plots.py" --latents "$LATENTS" --results "$RESULTS" --out "$PLOTS"
