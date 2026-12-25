#!/bin/bash
# cf#528 4 runs (run_brief_4runs.md: "The artefacts go to the results folder of run 3b (results/<run 3b>/), beside its stops of
# 10k to 40k"; "Commit the artefacts of 3Sphere (and 3Clean)"): the raw artefacts of 3Sphere or 3Clean, from the elisa copies,
# to the report folder of the PR (small files only: no .pth). collect.sh of runs 2 to 3c. The 2 runs of cf#513 are not here (the
# brief: the orchestrator of cf#513 writes their records).
#   3sphere: results/<run 3b>/, beside the files of run 3b (cf-528d), with names that do not replace them:
#     eval/60k/, eval/80k/ (score.log, tries, end, summary.txt, all_results.csv of each score); heads/<run 3b>_r4_<k>k_*_losses
#     .csv.gz; <run 3b>_r4_losses.csv.gz (the trainer of the resume); scores.csv: the rows of run 3b and the rows of 60k and 80k
#     (score_table.py of cf#513); run_3sphere.env, score_3sphere.env; logs_3sphere/ (the logs of the box run folder),
#     logs_elisa_3sphere/ (the logs of this runner), logs_box_3sphere/ (the copy check, the GPU tests); md5_record_3sphere.tsv,
#     s3_record_3sphere.tsv, md5_check_3sphere.txt; resume_check_3sphere.txt (check_resume.py).
#   3clean: results/<run 3d>/, the layout of run 3c.
#   scripts/runner4/: the scripts of this runner.
# A .gz file that holds the same CSV stays as it is.
#   bash collect4.sh <3sphere|3clean> <report folder>
set -euo pipefail
TAG=${1:?}; EXP=${2:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
case $TAG in
  3sphere) RUN=$R3B; D=/home/jupyter/cf_runs/cf-528/3sphere_cf-528e; OUT=$EXP/results/$RUN; S=_3sphere ;;
  3clean) RUN=${RUN3CLEAN:?}; D=/home/jupyter/cf_runs/cf-528/$RUN; OUT=$EXP/results/$RUN; S= ;;
  *) echo "tag: 3sphere or 3clean"; exit 2 ;;
esac
mkdir -p "$OUT/logs$S" "$OUT/logs_elisa$S" "$OUT/logs_box$S" "$OUT/heads" "$OUT/eval" "$EXP/scripts/runner4"
gz() {  # gzip -n $1 to $2, only when $2 does not hold the same CSV
  [ -e "$2" ] && gzip -dc "$2" | cmp -s - "$1" && return 0
  gzip -n -c "$1" > "$2.tmp" && mv "$2.tmp" "$2"
}
# the scores: one row for each summary.txt (score_table.py of cf#513, as build_scores.py of runs 2 to 3c)
python3 - "$D" "$OUT/scores.csv" "$RUN" <<'PY'
import csv, os, sys
sys.path.insert(0, "/tmp/contrastive-forecasting-528/reports/2026-12-01_timestral_backbone/scripts/box")
from score_table import run_scores
d, out, run = sys.argv[1:4]
cols = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs", "short_gm_mase", "short_gm_crps",
        "medium_gm_mase", "medium_gm_crps", "long_gm_mase", "long_gm_crps"]
order = {"ts": 0, "ts_c8192": 1, "ts_c1024": 2}
new = [[run, k, de, sha, m, c, n] + [x for t in ("short", "medium", "long") for x in tm.get(t, ("", ""))[:2]]
       for k, de, sha, m, c, n, tm in run_scores(d)]
old = []
if os.path.exists(out):
    with open(out) as f:
        old = [r for r in csv.reader(f)][1:]
keys = {(int(r[1]), r[2], r[3]) for r in new}
rows = [r for r in old if (int(r[1]), r[2], r[3]) not in keys] + new
rows.sort(key=lambda r: (int(r[1]), order.get(r[2], 9), r[2], r[3]))
with open(out + ".tmp", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(cols); w.writerows(rows)
os.replace(out + ".tmp", out)
print(f"{out}: {len(rows)} rows ({len(new)} from {d})")
PY
for f in "$D"/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/$(basename "$f").gz"; done
for f in "$D"/heads/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$OUT/heads/$(basename "$f").gz"; done
for d in "$D"/eval/*k/*_*/; do
  [ -d "$d" ] || continue
  o="$OUT/eval/$(basename "$(dirname "$d")")/$(basename "$d")"; mkdir -p "$o"
  for f in score.log tries end; do [ -e "$d/$f" ] && cp -p "$d/$f" "$o/"; done
  for f in summary.txt all_results.csv; do [ -e "$d/gift_eval_results/$f" ] && cp -p "$d/gift_eval_results/$f" "$o/"; done
done
cp -p "$D/run.env" "$OUT/run$S.env"; cp -p "$D/score.env" "$OUT/score$S.env"
cp -p "$D"/logs/*.log "$D"/logs/*.tsv "$D"/logs/*.csv "$D"/logs/*.txt "$D"/logs/trainer.* "$D"/logs/run.end "$OUT/logs$S/" 2> /dev/null || true
for f in md5_record.tsv s3_record.tsv md5_check.txt no_load.txt; do [ -e "$D/$f" ] && cp -p "$D/$f" "$OUT/${f%.*}$S.${f##*.}"; done
if [ "$TAG" = 3sphere ]; then
  for f in "$W"/logs/*; do
    [ -f "$f" ] || continue
    case $(basename "$f") in
      watch4.state|rent_cf-528e.log) continue ;;
      *lrep*|*mup*|s3_*wrong*) continue ;;   # the records of the cf#513 runs: the orchestrator of cf#513
      *cf-528f*|*cf-528g*|*3clean*) continue ;;   # cf-528f: the 7 cf#513 heads; cf-528g and the 3Clean setups: not 3Sphere
    esac
    cp -p "$f" "$OUT/logs_elisa$S/"
  done
  # logs_box: the logs of cf-528e outside the run folders (fetch_box_logs4.sh: the copy, the copy check, the GPU tests, the queue)
  for f in "$W"/logs/box/logs/*.log "$W"/logs/box/md5_check_box_logs.txt; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box$S/"; done
  mkdir -p "$OUT/logs_box$S/runner4"; for f in "$W"/logs/box/runner4/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box$S/runner4/"; done
else
  # 3clean: only the records of the 3Clean that runs (0ba21599 on cf-528g); the setups of 79a3b5cc, cdbf3977 and 6ca9d28a never ran
  for f in box_first_look_cf-528g.txt rent_cf-528g.log tonk_machine_cf-528g.txt tonk_gpu_cf-528g_0.txt tonk_gpu_cf-528g_1.txt \
           events_elisa.log events_elisa_3clean.log; do
    [ -f "$W/logs/$f" ] && cp -p "$W/logs/$f" "$OUT/logs_elisa/"
  done
  for f in setup_box4.log seed_gift_eval.log setup_base_box.log make_run4_3clean_0ba21599.log args_check_3clean_0ba21599.txt \
           start4g.log start_checks.txt pull_3clean.log check_local_copy.log destroy_cf-528g.log; do
    [ -f "$W/logs/cf-528g/$f" ] && cp -p "$W/logs/cf-528g/$f" "$OUT/logs_elisa/"
  done
  # logs_box: the logs of cf-528g outside the run folder (fetch_box_logs4.sh with FETCH_D=logs/cf-528g/box)
  for f in "$W"/logs/cf-528g/box/logs/*.log "$W"/logs/cf-528g/box/md5_check_box_logs.txt; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/"; done
  mkdir -p "$OUT/logs_box/runner4"; for f in "$W"/logs/cf-528g/box/runner4/*; do [ -f "$f" ] && cp -p "$f" "$OUT/logs_box/runner4/"; done
fi
[ "$TAG" = 3sphere ] && [ -e "$W/logs/resume_check.txt" ] && cp -p "$W/logs/resume_check.txt" "$OUT/resume_check_3sphere.txt"
for f in offers4.py rent4.sh setup_box4.sh copy_gift_anon.sh copy_gift_part.sh make_run4.sh args_check4.py mup_check.py gpu_tests4.sh \
         jobs4.py jobs4.json start4.sh start4_late.sh pull4.sh s3_put.py audit_s3.py check_resume.py watch4.sh wait4.sh collect4.sh \
         fetch_box_logs4.sh start4f.sh start4g.sh jobs4f.json jobs4g.json jobs4_v1.py \
         RUNNER_NOTES.md; do
  [ -e "$W/$f" ] && cp -p "$W/$f" "$EXP/scripts/runner4/"
done
echo "$(date -u +%FT%TZ) $OUT: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); scripts/runner4: $(ls "$EXP/scripts/runner4" | wc -l) files"
