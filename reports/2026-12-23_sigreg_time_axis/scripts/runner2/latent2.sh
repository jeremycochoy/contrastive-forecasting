#!/bin/bash
# cf#528 run 2 (run_brief_r2.md, "The early checks" 1): the mean cosine of h between 2 series at the same patch (and the lags),
# with scripts/latent_position.py of run 1 on the same 64 windows (windows.npz of /home/jupyter/cf_runs/cf-528/latent_position),
# on the CPU of elisa. The trainer writes no 2k save (--save-at 250,1000,166000 and --save-every 5000), thus the 1k and the 5k
# saves of run 2, beside the 1k and 5k saves of run 1 and [S64]; then the saves of run 2 at the stops 10k to 80k that are on
# elisa (md5_record.tsv of pull.sh). The code 0efdb47f: latents.py and score.py = those of 6d0067a1.
#   bash latent2.sh > logs/latent2.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k
R1=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
C2=/home/jupyter/cf_runs/cf-528/$R2/checkpoints; C1=/home/jupyter/cf_runs/cf-528/$R1/checkpoints
CS=/home/jupyter/cf_runs/cf-513/elisa_train/$S64/checkpoints
SCRIPT=/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/scripts/latent_position.py
args=()
for k in 1 5; do
  args+=("S64:$k=$CS/${S64}_${k}k.pth" "run1:$k=$C1/${R1}_${k}k.pth")
  [ -s "$C2/${R2}_${k}k.pth" ] && args+=("run2:$k=$C2/${R2}_${k}k.pth")
done
# the stops of the scores (the Orchestrator, 2026-12-24 23:5x UTC: the 3 cosines beside the scores of each stop). Run 1 and
# [S64] at these stops: results/latent_position.csv of run 1 (the same windows and script).
for k in 10 20 40 60 80; do
  grep -q -F "checkpoints/${R2}_${k}k.pth" "/home/jupyter/cf_runs/cf-528/$R2/md5_record.tsv" 2> /dev/null && args+=("run2:$k=$C2/${R2}_${k}k.pth")
done
cd "$(dirname "$SCRIPT")" || exit 2
echo "$(date -u +%FT%TZ) latent_position.py, code 0efdb47f, ${#args[@]} saves"
for a in "${args[@]}"; do md5sum "${a#*=}"; done
GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= /usr/bin/python3 "$SCRIPT" \
  /home/jupyter/cf_runs/cf-528/code_0efdb47f /home/jupyter/cf_runs/cf-528/latent_position "$W/logs/latent_position.csv" "${args[@]}"
echo "$(date -u +%FT%TZ) rc $?"
