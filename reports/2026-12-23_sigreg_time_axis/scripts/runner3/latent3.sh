#!/bin/bash
# cf#528 run 3 (run_brief_r3.md, "The early checks and the scores"): on the saves of run 3 that are on elisa (md5_record.tsv of
# pull.sh; the stops 1k, 5k, then 10k to 80k), on the CPU of elisa, with the same 64 windows (windows.npz of
# /home/jupyter/cf_runs/cf-528/latent_position) and the code 5271b73a:
#   - latent_position.py of run 1: the 3 mean cosines of h (2 series at the same patch, lag 1 and lag 512 patches, and the
#     other lags) -> logs/latent_position.csv
#   - latent_r2.py: the R2 of the linear map with a bias from h(t) to h(t+1) -> logs/latent_r2.csv
#   - residual_variance.py of 5271b73a: c, the variance of each coordinate of r = h(t+1) - f(t) -> logs/residual_variance.csv
# The references (runs 1 and 2 and [S64]): runner2/logs/latent_position.csv, logs/latent_r2_ref.csv, logs/residual_variance_ref.csv.
#   bash latent3.sh > logs/latent3.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R3=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregres1_b64_fb64_d2z80k
D=/home/jupyter/cf_runs/cf-528/$R3; C3=$D/checkpoints
S=/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/scripts
CODE=/home/jupyter/cf_runs/cf-528/code_5271b73a; WORK=/home/jupyter/cf_runs/cf-528/latent_position
args=()
for k in 1 5 10 20 40 60 80; do
  grep -q -F "checkpoints/${R3}_${k}k.pth" "$D/md5_record.tsv" 2> /dev/null && args+=("run3:$k=$C3/${R3}_${k}k.pth")
done
[ "${#args[@]}" -gt 0 ] || { echo "no save of run 3 on elisa"; exit 2; }
echo "$(date -u +%FT%TZ) latent3.sh, code 5271b73a, ${#args[@]} saves"
for a in "${args[@]}"; do md5sum "${a#*=}"; done
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd "$S" || exit 2
/usr/bin/python3 "$S/latent_position.py" "$CODE" "$WORK" "$W/logs/latent_position.csv" "${args[@]}"; echo "latent_position.py rc $?"
/usr/bin/python3 "$W/latent_r2.py" "$CODE" "$WORK" "$W/logs/latent_r2.csv" "${args[@]}"; echo "latent_r2.py rc $?"
/usr/bin/python3 "$S/residual_variance.py" "$CODE" "$WORK" "$W/logs/residual_variance.csv" "${args[@]}"; echo "residual_variance.py rc $?"
echo "$(date -u +%FT%TZ) end"
