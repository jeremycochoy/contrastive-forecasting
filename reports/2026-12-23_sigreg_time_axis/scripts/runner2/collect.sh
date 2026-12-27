#!/bin/bash
# cf#528 run 2 (collect.sh of run 1): the raw artefacts of run 2, from the elisa copies, to the report folder of the PR (small
# files only: no .pth).
#   results/<run 2>/: scores.csv (build_scores.py: the columns of the [S64] scores.csv); the losses CSV of the trainer and of
#     each head (gzip -n); eval/<k>k/<label>_<sha8>/: score.log, tries, end, and summary.txt and all_results.csv of
#     gift_eval_results/ (a folder name that .gitignore refuses); run.env and score.env; logs/: the logs of the run folder of
#     the box; logs_elisa/: the logs of the runner on elisa; logs_box/: the logs of the setup of cf-528b; md5_record.tsv,
#     s3_record.tsv, md5_check.txt; latent_position.csv (the latent measure of the early check, same windows as run 1).
#   scripts/runner2/: the scripts of the runner of run 2 (this folder of elisa).
# A .gz file that holds the same CSV stays as it is.
#   bash collect.sh <report folder>
set -euo pipefail
EXP=${1:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k
R1=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
D=/home/jupyter/cf_runs/cf-528/$RUN; OUT=$EXP/results/$RUN; WT=/tmp/contrastive-forecasting-528
mkdir -p "$OUT/logs" "$OUT/logs_elisa" "$OUT/logs_box" "$OUT/heads" "$OUT/eval" "$EXP/scripts/runner2"
gz() {  # gzip -n $1 to $2, only when $2 does not hold the same CSV
  [ -e "$2" ] && gzip -dc "$2" | cmp -s - "$1" && return 0
  gzip -n -c "$1" > "$2.tmp" && mv "$2.tmp" "$2"
}
git -C "$WT" show "origin/experiments:reports/2026-12-01_timestral_backbone/results/$S64/scores.csv" > "$W/logs/s64_scores.csv"
python3 "$W/build_scores.py" "$D" "$W/logs/s64_scores.csv" "$OUT/scores.csv" "$EXP/results/$R1/scores.csv" > "$W/logs/scores_table.txt"
for f in "$D"/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/$(basename "$f").gz"; done
for f in "$D"/heads/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/heads/$(basename "$f").gz"; done
for d in "$D"/eval/*k/*_*/; do
  [ -d "$d" ] || continue
  o="$OUT/eval/$(basename "$(dirname "$d")")/$(basename "$d")"; mkdir -p "$o"
  for f in score.log tries end; do [ -e "$d/$f" ] && cp -p "$d/$f" "$o/"; done
  for f in summary.txt all_results.csv; do [ -e "$d/gift_eval_results/$f" ] && cp -p "$d/gift_eval_results/$f" "$o/"; done
done
cp -p "$D/run.env" "$D/score.env" "$OUT/"
cp -p "$D"/logs/*.log "$D"/logs/*.tsv "$D"/logs/*.csv "$D"/logs/*.txt "$OUT/logs/" 2> /dev/null || true
for f in "$D"/logs/gpu*.last; do [ -e "$f" ] && cp -p "$f" "$OUT/logs/"; done
for f in md5_record.tsv s3_record.tsv md5_check.txt no_load.txt; do [ -e "$D/$f" ] && cp -p "$D/$f" "$OUT/"; done
for f in "$W"/logs/*; do
  case $(basename "$f") in wait_state|s64_scores.csv|s64_losses.csv.gz|s64_train.log|check_local_copy.log) continue ;; esac   # check_local_copy.log: in logs_box/
  [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/"
done
B2=/home/jupyter/cf_runs/cf-528/box_logs2
for f in "$B2"/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/"; done
[ -d "$B2/smoke2" ] && mkdir -p "$OUT/logs_box/smoke2" && cp -p "$B2"/smoke2/*.log "$OUT/logs_box/smoke2/" 2> /dev/null || true
[ -e "$W/logs/latent_position.csv" ] && cp -p "$W/logs/latent_position.csv" "$OUT/latent_position.csv"
for f in make_run.sh jobs_box.sh net_peers.py start_box.sh pull.sh s3_put.py args_check.py check_2k.py wait_event.sh build_scores.py \
         collect.sh setup_box2.sh copy_gift_part.sh gpu_tests_box2.sh speed_synth2.sh offers_total.py fetch_box_logs2.sh latent2.sh \
         fix_score.sh audit_s3.py wait_2k.sh RUNNER_NOTES.md; do
  [ -e "$W/$f" ] && cp -p "$W/$f" "$EXP/scripts/runner2/"
done
echo "$(date -u +%FT%TZ) $OUT: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); scripts/runner2: $(ls "$EXP/scripts/runner2" | wc -l) files"
