#!/bin/bash
# cf#528 3Clean (r before the sphere, SIGReg of f before the sphere, c = 0.73; code 0ba21599 on cf-528g): the latent
# measures of the report on the CPU of elisa, with the 64 windows of /home/jupyter/cf_runs/cf-528/latent_position (as
# measure3sphere.sh), on the saves of the stops given as arguments (in thousands of steps):
#   latent_position.py: the cosines of h
#   residual_variance.py: c on the sphere, the scale of h, cos(h, f), and c and the scale of f before the sphere
#   bash measure3clean.sh 1 5 > logs/measure3clean_1_5.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k
CK=/home/jupyter/cf_runs/cf-528/$R/checkpoints
S=/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/scripts
CODE=/home/jupyter/cf_runs/cf-528/code_0ba21599
WORK=/home/jupyter/cf_runs/cf-528/latent_position
saves=(); for k in "$@"; do saves+=("run3clean:$k=$CK/${R}_${k}k.pth"); done
tag=$(IFS=_; echo "$*")
echo "$(date -u +%FT%TZ) measure3clean.sh, stops $*"
for a in "${saves[@]}"; do md5sum "${a#*=}"; done
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd "$S" || exit 2
nice -n 19 /usr/bin/python3 "$S/latent_position.py" "$CODE" "$WORK" "$W/logs/latent_position_$tag.csv" "${saves[@]}"; echo "latent_position.py rc $?"
nice -n 19 /usr/bin/python3 "$S/residual_variance.py" "$CODE" "$WORK" "$W/logs/residual_variance_$tag.csv" "${saves[@]}"; echo "residual_variance.py rc $?"
echo "$(date -u +%FT%TZ) end"
