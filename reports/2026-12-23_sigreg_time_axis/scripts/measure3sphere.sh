#!/bin/bash
# cf#528 3Sphere (run 3b resumed from 50k to 80k on cf-528e): the latent measures of the report on the CPU of elisa, with the
# 64 windows of /home/jupyter/cf_runs/cf-528/latent_position (as latent3b.sh of runner3b):
#   latent_position.py (code 33e5df3d, the code of run 3b): the cosines of h at the stops 60k and 80k
#   residual_variance.py (code cdbf3977: queries with on_sphere): c, the scale of h, cos(h, f), and c with h and f before
#   the sphere, at 55k to 80k
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
CK=/home/jupyter/cf_runs/cf-528/3sphere_cf-528e/checkpoints
S=/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/scripts
WORK=/home/jupyter/cf_runs/cf-528/latent_position
pos=(); var=()
for k in 60 80; do pos+=("run3b:$k=$CK/${R}_r4_${k}k.pth"); done
for k in 55 60 65 70 75 80; do var+=("run3b:$k=$CK/${R}_r4_${k}k.pth"); done
echo "$(date -u +%FT%TZ) measure3sphere.sh"
for a in "${var[@]}"; do md5sum "${a#*=}"; done
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd "$S" || exit 2
nice -n 19 /usr/bin/python3 "$S/latent_position.py" /home/jupyter/cf_runs/cf-528/code_33e5df3d "$WORK" "$W/logs/latent_position.csv" "${pos[@]}"; echo "latent_position.py rc $?"
nice -n 19 /usr/bin/python3 "$S/residual_variance.py" /home/jupyter/cf_runs/cf-528/code_cdbf3977 "$WORK" "$W/logs/residual_variance.csv" "${var[@]}"; echo "residual_variance.py rc $?"
echo "$(date -u +%FT%TZ) end"
