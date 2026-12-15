#!/bin/bash
# cf#513, 2026-12-15: the record of a stop K of the d192h8 run (timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k)
# after its head and its 2 scores on a head box. It is stop_stage2.sh for this run:
#   1. the score code of the stop: the first of 384eda78 and 04a7ce72 with its 2 summaries on elisa;
#   2. stop_<K>k.md: d192h8_stop_table.py (our 2 scores, the 3 terms, the Timestral run moirai_cov8h_d2z at the same
#      step, the second stage with no L_rep at the same stop, the curves);
#   3. the 2 rows of the stop in scores.csv of the run (the columns of the other runs, score_sha = the code);
#   4. the eval folders of the stop (no .pth), the head losses CSV (gzip -n), the box logs of the head and the S3 lines.
# LABEL: the box of the head (the dispatch log names it).
#   LABEL=<label> bash stop_d192h8.sh <K>
set -uo pipefail
K="${1:?}"; LABEL="${LABEL:?}"; RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; VS=timestral_w8192_align_cov_rep0_d2z80k
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone; D=$EXP/results/$RUN
SHA=""
for s in 384eda78 04a7ce72; do
  [ -s "$CF/$RUN/eval/${K}k/b4_$s/gift_eval_results/summary.txt" ] && [ -s "$CF/$RUN/eval/${K}k/b4_c1024_$s/gift_eval_results/summary.txt" ] && { SHA=$s; break; }
done
[ -n "$SHA" ] || { echo "ABORT: the 2 scores of ${K}k are not on elisa"; exit 2; }
echo "the code of the head and the scores of the ${K}k stop: $SHA (box $LABEL)"
mkdir -p "$D"
python3 "$EXP/scripts/sigrege01/d192h8_stop_table.py" "$K" --vs "$VS" > "$D/stop_${K}k.md" || { echo "ABORT: the table"; exit 2; }
python3 - "$CF/$RUN/eval/${K}k" "$D/scores.csv" "$RUN" "$K" "$SHA" << 'EOF'
import re
import sys
from pathlib import Path
ev, out, run, k, sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
head = "run,stop_k,decode,score_sha,gm_mase,gm_crps,configs,short_gm_mase,short_gm_crps,medium_gm_mase,medium_gm_crps,long_gm_mase,long_gm_crps"
have = out.read_text() if out.is_file() else head + "\n"
for label in ("b4", "b4_c1024"):
    t = (ev / f"{label}_{sha}" / "gift_eval_results" / "summary.txt").read_text()
    m = re.search(r"^GM-MASE \((\d+) configs\): ([0-9.]+)", t, re.M)
    c = re.search(r"^GM-CRPS \(\d+ configs\): ([0-9.]+)", t, re.M)
    row = [run, k, label, sha, str(float(m.group(2))), str(float(c.group(1))), m.group(1)]
    for term in ("short", "medium", "long"):
        row += [str(float(x)) for x in re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M).groups()]
    line = ",".join(row)
    if line not in have:
        have += line + "\n"
out.write_text(have)
EOF
mkdir -p "$D/eval/${K}k" "$D/heads"
(cd "$CF/$RUN/eval/${K}k" && find . -type f ! -name '*.pth' -print0 | xargs -0 -I{} cp --parents {} "$D/eval/${K}k/")
for f in "$CF/$RUN"/heads/checkpoints/*_"${K}"k_resblock*_losses.csv; do [ -s "$f" ] && gzip -n -c "$f" > "$D/heads/$(basename "$f").gz"; done
L=$CF/$RUN/logs_box_${LABEL}_${K}k; if [ -d "$L" ]; then mkdir -p "$D/logs_${LABEL}_${K}k" && cp -p "$L"/*.log "$D/logs_${LABEL}_${K}k/"; fi
cp -p "$CF/rep0_scratch/logs/pull_${K}k_${LABEL}.log" "$D/logs/" 2> /dev/null
cat "$D/stop_${K}k.md"
echo "S3 record of ${K}k:"; grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$CF/$RUN/s3_box_record.tsv"
grep -l -E "hf_[A-Za-z0-9]{20,}" -r "$D" && echo "ABORT: a token in the results" && exit 2
git -C "$W" status --short | head -n 30
