#!/bin/bash
# cf#528 λ=1/10 (run_brief_lambda10.md: "Commit the artefacts of the run in its results folder
# reports/2026-12-23_sigreg_time_axis/results/<run>/ and your scripts ... Commit only your own paths: I add the latent measures to
# the same folder"): collect6.sh of runner6 for lambda10, with the 4 boxes of the run (cf-528j, cf-528k and cf-528l stopped;
# cf-528m on demand, the run) and the scripts of runner7 (scripts/runner7/). Small files only: no .pth.
#   results/<run>/: scores.csv (score_table.py of cf#513), the losses CSVs (.gz), heads/<run>_<k>k_*_losses.csv.gz, eval/<k>k/
#   <label>_<sha8>/ (score.log, tries, end, summary.txt, all_results.csv), run.env, score.env, logs/ (the logs of the box run
#   folder), md5_record.tsv, s3_record.tsv, md5_check.txt, logs_elisa/ (the records of this runner; logs_elisa/<box>/: those of
#   each stopped box), logs_box/ (the logs of cf-528m outside the run folder: the GPU tests, the queue, the hash check),
#   logs_box/<box>/ (the small files of the run folders of the stopped boxes cf-528j and cf-528k: the CSV of their first steps
#   as <box>_partial_losses.csv.gz, their logs). The cf#528 orchestrator (13:4x UTC): no partial CSV of a stopped box under a
#   name <run>*_losses.csv.gz in results/<run>/ (plot_loss_parts.py reads each such file as a resume file).
# A .gz file that holds the same CSV stays as it is.
#   bash collect7.sh lambda10 <report folder>
set -euo pipefail
TAG=${1:?}; EXP=${2:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case $TAG in
  lambda10) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k ;;
  *) echo "tag: lambda10"; exit 2 ;;
esac
D=/home/jupyter/cf_runs/cf-528/$RUN; OUT=$EXP/results/$RUN; S=$EXP/scripts/runner7
mkdir -p "$OUT/logs" "$OUT/logs_elisa" "$OUT/logs_box" "$OUT/heads" "$OUT/eval" "$S/box" "$S/run_files" "$S/test_jobs7"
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
  for f in score.log tries end; do [ -e "$d/$f" ] && cp -p "$d/$f" "$o/"; done
  for f in summary.txt all_results.csv; do [ -e "$d/gift_eval_results/$f" ] && cp -p "$d/gift_eval_results/$f" "$o/"; done
done
cp -p "$D/run.env" "$OUT/run.env"; cp -p "$D/score.env" "$OUT/score.env"
# head_lookahead.py: the copy of run_files/ (the file of the run folder, md5 520d4254, with its docstring in ASD-STE100: no
# semicolon, the lint of the PR); train_lookahead.py: the file of the run folder (d70738ca)
[ -e "$D/head_lookahead.py" ] && cp -p "$W/run_files/head_lookahead.py" "$OUT/head_lookahead.py"
[ -e "$D/train_lookahead.py" ] && cp -p "$D/train_lookahead.py" "$OUT/train_lookahead.py"
cp -p "$D"/logs/*.log "$D"/logs/*.tsv "$D"/logs/*.csv "$D"/logs/*.txt "$D"/logs/trainer.* "$D"/logs/run.end "$D"/logs/heads_stopped "$OUT/logs/" 2> /dev/null || true
for f in md5_record.tsv s3_record.tsv md5_check.txt no_load.txt; do [ -e "$D/$f" ] && cp -p "$D/$f" "$OUT/$f"; done
# logs_elisa: the records of this runner (each file but the state of wait7.sh), and those of the stopped boxes (logs/<box>/)
for f in "$W"/logs/*; do
  [ -f "$f" ] || continue
  [ "$(basename "$f")" = wait7.state ] && continue
  cp -p "$f" "$OUT/logs_elisa/"
done
mkdir -p "$OUT/logs_elisa/gpu_tests"; for f in "$W"/logs/gpu_tests/*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/gpu_tests/"; done
for b in cf-528j cf-528k cf-528l; do
  [ -d "$W/logs/$b" ] || continue
  mkdir -p "$OUT/logs_elisa/$b"
  for f in "$W"/logs/$b/*; do [ -f "$f" ] && [ "$(basename "$f")" != wait7.state ] && cp -p "$f" "$OUT/logs_elisa/$b/"; done
  [ -d "$W/logs/$b/gpu_tests" ] && { mkdir -p "$OUT/logs_elisa/$b/gpu_tests"; for f in "$W"/logs/$b/gpu_tests/*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_elisa/$b/gpu_tests/"; done; }
done
# logs_box: the logs of cf-528m outside the run folder (fetch_box_logs7.sh)
for f in "$W"/logs/box/logs/*.log "$W"/logs/box/md5_check_box_logs.txt; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/"; done
mkdir -p "$OUT/logs_box/runner7/logs" "$OUT/logs_box/runner7/check_c"
for f in "$W"/logs/box/runner7/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner7/"; done
for f in "$W"/logs/box/runner7/logs/* "$W"/logs/box/runner7/check_c/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner7/${f#$W/logs/box/runner7/}"; done
# the stopped boxes cf-528j and cf-528k: the small files of their run folders (no .pth), in logs_box/<box>/
for b in cf-528j cf-528k; do
  J=$W/${b}_run_folder; [ -d "$J" ] || continue
  mkdir -p "$OUT/logs_box/$b/logs"
  n=0; for f in "$J"/checkpoints/*_losses.csv; do [ -s "$f" ] && { n=$((n + 1)); gz "$f" "$OUT/logs_box/$b/${b}_partial_losses.csv.gz"; }; done
  [ "$n" -le 1 ] || { echo "$b: $n losses CSVs"; exit 2; }
  for f in "$J"/logs/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/$b/logs/"; done
  for f in md5_record.tsv s3_record.tsv run.env; do [ -e "$J/$f" ] && cp -p "$J/$f" "$OUT/logs_box/$b/$f"; done
done
# scripts/runner7: the scripts of this runner
for f in offers7.py rent7.sh setup_box7.sh make_run7.sh args_check7.py gpu_tests7.sh jobs7.py jobs7.json start7.sh start7r.sh pull7.sh \
         s3_put.py audit_s3.py wait7.sh watch7.sh end7.sh collect7.sh fetch_box_logs7.sh score_line7.py resume7.sh head_stream.py \
         la_stream_hash.py rate7.py head_check7.py box.env RUNNER_NOTES.md; do
  [ -e "$W/$f" ] && cp -p "$W/$f" "$S/"
done
for f in "$W"/box/*.sh; do cp -p "$f" "$S/box/"; done
for f in head_lookahead.py train_lookahead.py; do cp -p "$W/run_files/$f" "$S/run_files/"; done
cp -p "$W/test_jobs7/make_fake.sh" "$S/test_jobs7/"
echo "$(date -u +%FT%TZ) $OUT: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); scripts/runner7: $(find "$S" -type f | wc -l) files"
