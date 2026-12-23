#!/bin/bash
# cf#513, 2026-12-23 (run_ablation_brief.md: "When your box has no job and no open job fits it: tell me"): the final check of cf-513az
# with box_final_check.sh of w32k_p16 (as final_check_ar.sh of box_ar): no job of ours on the box; for each run and its stops that this
# box scored (the head claims of cf-513az in ablation_claims/), s3_heads_check.py, eval_to_s3.py and s3_complete_check.py; the small
# files of the box to box_archive/cf-513az_2026-12-22/; our token file deleted (TOKENS=delete).
#   bash final_check_az.sh > logs/cf-513az_final_check.log 2>&1
set -uo pipefail
C=/home/jupyter/cf_runs/cf-513/ablation_claims
declare -A ST=()
for d in "$C"/*_[0-9]*k/; do
  n=$(basename "$d"); [ "$(cut -d' ' -f1 "$d/owner.txt" 2> /dev/null)" = cf-513az ] || continue
  run=${n%_*k}; k=${n##*_}; k=${k%k}; [[ "$k" =~ ^[0-9]+$ ]] || continue
  ST[$run]="${ST[$run]:+${ST[$run]},}$k"
done
args=(); for run in "${!ST[@]}"; do args+=("$run:${ST[$run]}"); done
echo "$(date -u +%FT%TZ) final cf-513az: ${#args[@]} runs, stops: $(for a in "${args[@]}"; do echo -n "${a##*_d2z80k}; "; done)"
DAY=2026-12-22 TOKENS=delete bash /home/jupyter/cf_runs/cf-513/w32k_p16/box_final_check.sh cf-513az root@173.33.226.238 22789 "${args[@]}"
