#!/bin/bash
# cf#528: the 3 cosines of h (latent_position.py) on the 80k saves of [E+Lrep] and [F+Lrep] (EMA teacher), the saves
# whose c and scales residual_variance.csv gives. The same 64 windows and code as measure_lambda10.sh, on the CPU of elisa:
#   bash measure_ema_cosines.sh > logs/measure_ema_cosines.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E=/home/jupyter/cf_runs/paper-latents/ckpt/timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_80k.pth
F=/home/jupyter/cf_runs/cf-528/c_measure/timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k_r2_80k.pth
CODE=/home/jupyter/cf_runs/cf-528/code_0ba21599
WORK=/home/jupyter/cf_runs/cf-528/latent_position
echo "$(date -u +%FT%TZ) measure_ema_cosines.sh"
md5sum "$E" "$F"
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd "$W" || exit 2
nice -n 19 /usr/bin/python3 "$W/latent_position.py" "$CODE" "$WORK" "$W/logs/latent_position_ema_80k.csv" \
  "E+Lrep:80=$E" "F+Lrep:80=$F"; echo "latent_position.py rc $?"
echo "$(date -u +%FT%TZ) end"
