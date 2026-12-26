#!/usr/bin/env bash
# The latents of the 4 models of the paper and their probes, with the code and the method of report #525
# (contrastive-forecasting PR 526, reports/2026-12-21_latent_comparison). models.py names the 4 models.
#
#   run_paper.sh setup     the code of Timestral (timestral-reproduction 24afa22) and the 2 saves of our models from S3
#   run_paper.sh smoke     2 configurations, 8 rows each -> $W/smoke_<time>
#   run_paper.sh extract   97 configurations, at most 256 rows each -> $W/latents_80k (GPU, about 6 minutes, < 1 GB)
#   run_paper.sh analyse   the parts quality and baseline of analyse.py -> $W/results (CPU only)
set -euo pipefail
W=/home/jupyter/cf_runs/paper-latents
HERE=$W/code/reports/2026-12-21_latent_comparison
PY=/usr/bin/python3
CODE=$W/code/timestral_repro_24afa22
export PYTHONPATH=$CODE:/home/jupyter/research_runs/timestral_official/timestral/src
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
export OPENBLAS_NUM_THREADS=1

gpu() {   # the GPU with the most free memory
  local free
  free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  echo "${free%%,*}"
}

case "${1:-}" in
  setup)
    if [ ! -d "$CODE/timestral_repro" ]; then
      mkdir -p "$CODE"
      git -C /home/jupyter/timestral-reproduction archive 24afa22 timestral_repro | tar -x -C "$CODE"
    fi
    mkdir -p "$W/ckpt"
    for run in timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k \
               timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; do
      name=${run}_80k.pth
      [ -s "$W/ckpt/$name" ] && continue
      aws --profile claude-code-ec2 s3 cp --only-show-errors \
        "s3://model.artifacts/manual/cf_runs/cf-513/$run/ckpt/$name" "$W/ckpt/$name.tmp"
      mv "$W/ckpt/$name.tmp" "$W/ckpt/$name"
    done
    ls -la "$W/ckpt" "$CODE"
    ;;
  smoke)
    OUT=$W/smoke_$(date +%Y%m%d_%H%M%S)
    G=$(gpu); echo "GPU $G -> $OUT"
    CUDA_VISIBLE_DEVICES=$G $PY "$HERE/scripts/extract.py" --out "$OUT/latents" \
      --configs '^(m4_weekly|solar/H)/short$' --rows 8
    ;;
  extract)
    G=$(gpu); echo "GPU $G -> $W/latents_80k"
    CUDA_VISIBLE_DEVICES=$G $PY "$HERE/scripts/extract.py" --out "$W/latents_80k"
    ;;
  analyse)
    CUDA_VISIBLE_DEVICES= nice -n 10 $PY "$HERE/scripts/analyse.py" --latents "$W/latents_80k" --out "$W/results" \
      --jobs "${JOBS:-6}" --parts quality baseline
    ;;
  *)
    echo "usage: run_paper.sh setup|smoke|extract|analyse" >&2; exit 1 ;;
esac
