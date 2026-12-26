#!/bin/bash
# cf#528 3Sphere@1 and 3Clean@1 (L_align at 1, --align-weight 0.25): the latent measures of the report on the CPU of
# elisa, with the 64 windows of /home/jupyter/cf_runs/cf-528/latent_position, on the saves of the stops given as
# arguments (in thousands of steps):
#   latent_position.py: the cosines of h
#   residual_variance.py: c on the sphere, the scale of h, cos(h, f), and c and the scale of f before the sphere
#   bash measure_lalign1.sh <sphere|clean> 1 5 > logs/measure_<run>_1_5.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$1" in
  sphere) R=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
          TAG=run3sphere_lalign1 ;;
  clean)  R=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k
          TAG=run3clean_lalign1 ;;
  *) echo "first argument: sphere or clean"; exit 2 ;;
esac
shift
CK=/home/jupyter/cf_runs/cf-528/$R/checkpoints
S=/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/scripts
CODE=/home/jupyter/cf_runs/cf-528/code_0ba21599
WORK=/home/jupyter/cf_runs/cf-528/latent_position
saves=(); for k in "$@"; do saves+=("$TAG:$k=$CK/${R}_${k}k.pth"); done
tag=$(IFS=_; echo "$*")
echo "$(date -u +%FT%TZ) measure_lalign1.sh $TAG, stops $*"
for a in "${saves[@]}"; do md5sum "${a#*=}"; done
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd "$S" || exit 2
nice -n 19 /usr/bin/python3 "$S/latent_position.py" "$CODE" "$WORK" "$W/logs/latent_position_${TAG}_$tag.csv" "${saves[@]}"; echo "latent_position.py rc $?"
nice -n 19 /usr/bin/python3 "$S/residual_variance.py" "$CODE" "$WORK" "$W/logs/residual_variance_${TAG}_$tag.csv" "${saves[@]}"; echo "residual_variance.py rc $?"
echo "$(date -u +%FT%TZ) end"
