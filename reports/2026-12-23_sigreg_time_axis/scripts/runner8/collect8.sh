#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md: "Commit the artefacts of the run in its results folder
# reports/2026-12-23_sigreg_time_axis/results/<run>/ and your scripts ... Commit only your own paths: I add the latent measures to
# the same folder"): collect7.sh of runner7 for lambda100 on cf-528n, with the scripts of runner8 (scripts/runner8/). Small files
# only: no .pth.
#   results/<run>/: scores.csv (score_table.py of cf#513), the losses CSVs (.gz), heads/<run>_<k>k_*_losses.csv.gz, eval/<k>k/
#   <label>_<sha8>/ (score.log.gz, tries, end, summary.txt, all_results.csv), run.env, score.env, head_lookahead.py,
#   train_lookahead.py, logs/ (the logs of the box run folder), md5_record.tsv, s3_record.tsv, md5_check.txt, logs_elisa/ (the
#   records of this runner; logs_elisa/<box>/: those of each stopped box), logs_box/ (the logs of cf-528n outside the run folder:
#   the GPU tests, the queue, the stream test).
# The score.log files go in as .gz (runner7, c234886b: the PR diff must fit the review input). A .gz file that holds the same file
# stays as it is.
#   bash collect8.sh lambda100 <report folder>
set -euo pipefail
TAG=${1:?}; EXP=${2:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case $TAG in
  lambda100) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k ;;
  *) echo "tag: lambda100"; exit 2 ;;
esac
D=/home/jupyter/cf_runs/cf-528/$RUN; OUT=$EXP/results/$RUN; S=$EXP/scripts/runner8
mkdir -p "$OUT/logs" "$OUT/logs_elisa" "$OUT/logs_box" "$OUT/heads" "$OUT/eval" "$S/box" "$S/box_files" "$S/run_files" "$S/test_jobs8"
gz() {  # gzip -n $1 to $2, only when $2 does not hold the same CSV
  [ -e "$2" ] && gzip -dc "$2" | cmp -s - "$1" && return 0
  gzip -n -c "$1" > "$2.tmp" && mv "$2.tmp" "$2"
}
# the scores: one row for each summary.txt (score_table.py of cf#513, as collect6.sh)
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
  for f in tries end; do [ -e "$d/$f" ] && cp -p "$d/$f" "$o/"; done
  [ -e "$d/score.log" ] && gz "$d/score.log" "$o/score.log.gz"
  for f in summary.txt all_results.csv; do [ -e "$d/gift_eval_results/$f" ] && cp -p "$d/gift_eval_results/$f" "$o/"; done
done
cp -p "$D/run.env" "$OUT/run.env"; cp -p "$D/score.env" "$OUT/score.env"
# head_lookahead.py (256a4c1c) and train_lookahead.py (d70738ca): the files of the run folder
[ -e "$D/head_lookahead.py" ] && cp -p "$D/head_lookahead.py" "$OUT/head_lookahead.py"
[ -e "$D/train_lookahead.py" ] && cp -p "$D/train_lookahead.py" "$OUT/train_lookahead.py"
cp -p "$D"/logs/*.log "$D"/logs/*.tsv "$D"/logs/*.csv "$D"/logs/*.txt "$D"/logs/trainer.* "$D"/logs/run.end "$D"/logs/heads_stopped "$OUT/logs/" 2> /dev/null || true
for f in md5_record.tsv s3_record.tsv md5_check.txt no_load.txt; do [ -e "$D/$f" ] && cp -p "$D/$f" "$OUT/$f"; done
# logs_elisa: the records of this runner (each file but the state of wait8.sh), and those of the stopped boxes (logs/<box>/)
for f in "$W"/logs/*; do
  [ -f "$f" ] || continue
  [ "$(basename "$f")" = wait8.state ] && continue
  cp -p "$f" "$OUT/logs_elisa/"
done
mkdir -p "$OUT/logs_elisa/gpu_tests"; for f in "$W"/logs/gpu_tests/*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/gpu_tests/"; done
for b in $(cd "$W/logs" && ls -d cf-528* 2> /dev/null); do   # the stopped boxes (none if no stop)
  [ -d "$W/logs/$b" ] || continue
  mkdir -p "$OUT/logs_elisa/$b"
  for f in "$W"/logs/$b/*; do [ -f "$f" ] && [ "$(basename "$f")" != wait8.state ] && cp -p "$f" "$OUT/logs_elisa/$b/"; done
  [ -d "$W/logs/$b/gpu_tests" ] && { mkdir -p "$OUT/logs_elisa/$b/gpu_tests"; for f in "$W"/logs/$b/gpu_tests/*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/$b/gpu_tests/"; done; }
done
# logs_box: the logs of cf-528n outside the run folder (fetch_box_logs8.sh)
for f in "$W"/logs/box/logs/*.log "$W"/logs/box/md5_check_box_logs.txt; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/"; done
mkdir -p "$OUT/logs_box/runner8/logs"
for f in "$W"/logs/box/runner8/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner8/"; done
for f in "$W"/logs/box/runner8/logs/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner8/logs/"; done
# the stopped boxes: the small files of their run folders (no .pth), in logs_box/<box>/
for b in $(cd "$W" && ls -d cf-528*_run_folder 2> /dev/null | sed 's/_run_folder$//'); do
  J=$W/${b}_run_folder; [ -d "$J" ] || continue
  mkdir -p "$OUT/logs_box/$b/logs"
  n=0; for f in "$J"/checkpoints/*_losses.csv; do [ -s "$f" ] && { n=$((n + 1)); gz "$f" "$OUT/logs_box/$b/${b}_partial_losses.csv.gz"; }; done
  [ "$n" -le 1 ] || { echo "$b: $n losses CSVs"; exit 2; }
  for f in "$J"/logs/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/$b/logs/"; done
  for f in md5_record.tsv s3_record.tsv run.env; do [ -e "$J/$f" ] && cp -p "$J/$f" "$OUT/logs_box/$b/$f"; done
done
# scripts/runner8: the scripts of this runner
for f in offers8.py rent8.sh setup_box8.sh gpu_tests8.sh make_run8.sh args_check8.py adamw_groups8.py same_init8.py jobs8.py jobs8.json \
         start8.sh start8r.sh resume8.sh pull8.sh s3_put.py audit_s3.py scores_gate8.sh credit_head8.sh wait8.sh head_saves8.sh end8.sh collect8.sh \
         fetch_box_logs8.sh score_line8.py box.env RUNNER_NOTES.md; do
  [ -e "$W/$f" ] && cp -p "$W/$f" "$S/"
done
for f in "$W"/box/*.sh; do cp -p "$f" "$S/box/"; done
for f in "$W"/box_files/*; do cp -p "$f" "$S/box_files/"; done
for f in head_lookahead.py train_lookahead.py; do cp -p "$W/run_files/$f" "$S/run_files/"; done
cp -p "$W/test_jobs8/make_fake8.sh" "$S/test_jobs8/"
echo "$(date -u +%FT%TZ) $OUT: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); scripts/runner8: $(find "$S" -type f | wc -l) files"
