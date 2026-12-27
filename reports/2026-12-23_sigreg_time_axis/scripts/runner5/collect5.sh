#!/bin/bash
# cf#528 L_align 1 (run_brief_lalign1.md: "Commit the artefacts of each run in its results folder of
# reports/2026-12-23_sigreg_time_axis/results/"): the raw artefacts of 3Sphere@1 or 3Clean@1, from the elisa copies, to the report
# folder of the PR (small files only: no .pth). collect4.sh of runner4 (the 3clean layout) for the 2 runs of cf-528h:
#   results/<run>/: scores.csv (score_table.py of cf#513), <run>_losses.csv.gz, heads/<run>_<k>k_*_losses.csv.gz, eval/<k>k/
#   <label>_<sha8>/ (score.log, tries, end, summary.txt, all_results.csv), run.env, score.env, logs/ (the logs of the box run
#   folder), md5_record.tsv, s3_record.tsv, md5_check.txt, logs_elisa/ (the records of this runner for the box and for the run),
#   logs_box/ (the logs of cf-528h outside the run folders: the copy, the copy check, the GPU tests, the queue).
#   scripts/runner5/: the scripts of this runner.
# The orchestrator adds the latent measures to the same results folders: this script writes only its own paths.
# A .gz file that holds the same CSV stays as it is.
#   bash collect5.sh <3sphere1|3clean1> <report folder>
set -euo pipefail
TAG=${1:?}; EXP=${2:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case $TAG in
  3sphere1) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k ;;
  3clean1) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k ;;
  *) echo "tag: 3sphere1 or 3clean1"; exit 2 ;;
esac
D=/home/jupyter/cf_runs/cf-528/$RUN; OUT=$EXP/results/$RUN
mkdir -p "$OUT/logs" "$OUT/logs_elisa" "$OUT/logs_box" "$OUT/heads" "$OUT/eval" "$EXP/scripts/runner5"
gz() {  # gzip -n $1 to $2, only when $2 does not hold the same CSV
  [ -e "$2" ] && gzip -dc "$2" | cmp -s - "$1" && return 0
  gzip -n -c "$1" > "$2.tmp" && mv "$2.tmp" "$2"
}
# the scores: one row for each summary.txt (score_table.py of cf#513, as collect4.sh)
python3 - "$D" "$OUT/scores.csv" "$RUN" <<'PY'
import csv, os, sys
sys.path.insert(0, "/tmp/contrastive-forecasting-528/reports/2026-12-01_timestral_backbone/scripts/box")
from score_table import run_scores
d, out, run = sys.argv[1:4]
cols = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs", "short_gm_mase", "short_gm_crps",
        "medium_gm_mase", "medium_gm_crps", "long_gm_mase", "long_gm_crps"]
order = {"ts": 0, "ts_c8192": 1, "ts_c1024": 2}
rows = [[run, k, de, sha, m, c, n] + [x for t in ("short", "medium", "long") for x in tm.get(t, ("", ""))[:2]]
        for k, de, sha, m, c, n, tm in run_scores(d)]
rows.sort(key=lambda r: (int(r[1]), order.get(r[2], 9), r[2], r[3]))
with open(out + ".tmp", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(cols); w.writerows(rows)
os.replace(out + ".tmp", out)
print(f"{out}: {len(rows)} rows from {d}")
PY
for f in "$D"/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/$(basename "$f").gz"; done
for f in "$D"/heads/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/heads/$(basename "$f").gz"; done
for d in "$D"/eval/*k/*_*/; do
  [ -d "$d" ] || continue
  o="$OUT/eval/$(basename "$(dirname "$d")")/$(basename "$d")"; mkdir -p "$o"
  for f in score.log tries end; do [ -e "$d/$f" ] && cp -p "$d/$f" "$o/"; done
  for f in summary.txt all_results.csv; do [ -e "$d/gift_eval_results/$f" ] && cp -p "$d/gift_eval_results/$f" "$o/"; done
done
cp -p "$D/run.env" "$OUT/run.env"; cp -p "$D/score.env" "$OUT/score.env"
cp -p "$D"/logs/*.log "$D"/logs/*.tsv "$D"/logs/*.csv "$D"/logs/*.txt "$D"/logs/trainer.* "$D"/logs/run.end "$OUT/logs/" 2> /dev/null || true
for f in md5_record.tsv s3_record.tsv md5_check.txt no_load.txt; do [ -e "$D/$f" ] && cp -p "$D/$f" "$OUT/$f"; done
# logs_elisa: the records of the box (both runs) and of this run (not the other run)
other=3clean1; [ "$TAG" = 3clean1 ] && other=3sphere1
for f in "$W"/logs/*; do
  [ -f "$f" ] || continue
  case $(basename "$f") in
    wait5.state) continue ;;
    *"$other"*) continue ;;
  esac
  cp -p "$f" "$OUT/logs_elisa/"
done
mkdir -p "$OUT/logs_elisa/gpu_tests"; for f in "$W"/logs/gpu_tests/*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/gpu_tests/"; done
# logs_box: the logs of cf-528h outside the run folders (fetch_box_logs5.sh)
for f in "$W"/logs/box/logs/*.log "$W"/logs/box/md5_check_box_logs.txt; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/"; done
mkdir -p "$OUT/logs_box/runner5"; for f in "$W"/logs/box/runner5/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner5/"; done
for f in offers5.py rent5.sh box/first_look.sh setup_box5.sh copy_gift_anon.sh copy_gift_part.sh make_run5.sh args_check5.py \
         gpu_tests5.sh jobs5.py jobs5.json start5.sh pull5.sh s3_put.py audit_s3.py wait5.sh collect5.sh fetch_box_logs5.sh \
         test_jobs5/make_fake.sh RUNNER_NOTES.md; do
  [ -e "$W/$f" ] && cp -p "$W/$f" "$EXP/scripts/runner5/"
done
echo "$(date -u +%FT%TZ) $OUT: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); scripts/runner5: $(ls "$EXP/scripts/runner5" | wc -l) files"
