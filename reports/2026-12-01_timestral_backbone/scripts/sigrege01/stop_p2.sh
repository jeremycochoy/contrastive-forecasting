#!/bin/bash
# cf#513, 2026-12-16: the record of the 80k stop of phase 2 of the d192h8 run (timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k)
# after its head and its 3 scores on cf-513ah. It is stop_d192h8.sh for phase 2:
#   1. the 3 summaries of the stop on elisa (code 3c5e53e4: b4 = the context 32,768, b4_c8192, b4_c1024);
#   2. stop_80k.md: p2_stop_table.py (phase 2 against stage one at 80k, Timestral 8k and Timestral 32k at 80k, the terms);
#   3. the 3 rows of the stop in scores.csv of the run (the columns of the other runs, score_sha = the code);
#   4. the eval folders of the stop (no .pth), the head losses CSV (gzip -n), the box logs of the head, the GPU samples of
#      the head (head80_gpu.csv, gzip -n; head80_rows.tsv), the S3 lines of the stop.
#   bash stop_p2.sh
set -uo pipefail
K=80; LABEL=cf-513ah; SHA=3c5e53e4; RUN=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone; D=$EXP/results/$RUN
for l in b4 b4_c8192 b4_c1024; do
  [ -s "$CF/$RUN/eval/${K}k/${l}_$SHA/gift_eval_results/summary.txt" ] || { echo "ABORT: no $l score of ${K}k on elisa"; exit 2; }
done
mkdir -p "$D"
python3 "$EXP/scripts/sigrege01/p2_stop_table.py" > "$D/stop_${K}k.md" || { echo "ABORT: the table"; exit 2; }
python3 - "$CF/$RUN/eval/${K}k" "$D/scores.csv" "$RUN" "$K" "$SHA" << 'EOF'
import re
import sys
from pathlib import Path
ev, out, run, k, sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
head = "run,stop_k,decode,score_sha,gm_mase,gm_crps,configs,short_gm_mase,short_gm_crps,medium_gm_mase,medium_gm_crps,long_gm_mase,long_gm_crps"
have = out.read_text() if out.is_file() else head + "\n"
for label in ("b4", "b4_c8192", "b4_c1024"):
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
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
BOX=root@182.165.181.89 PORT=40006 bash "$CF/runner/key_heal.sh" > /dev/null 2>&1
timeout 300 rsync -a --include='head80_*' --include='score_loop.log' --include='follow_heads.log' --exclude='*' \
  -e "ssh -p 40006 $O" "root@182.165.181.89:/workspace/cf513/$RUN/logs/" "$CF/$RUN/logs_box/" < /dev/null || echo "the pull of the box logs failed"
L=$CF/$RUN/logs_box_${LABEL}_${K}k; mkdir -p "$D/logs_${LABEL}_${K}k"
[ -d "$L" ] && cp -p "$L"/*.log "$D/logs_${LABEL}_${K}k/" 2> /dev/null
for f in head80_rows.tsv head80_sampler.log score_loop.log follow_heads.log; do [ -s "$CF/$RUN/logs_box/$f" ] && cp -p "$CF/$RUN/logs_box/$f" "$D/logs_${LABEL}_${K}k/"; done
[ -s "$CF/$RUN/logs_box/head80_gpu.csv" ] && gzip -n -c "$CF/$RUN/logs_box/head80_gpu.csv" > "$D/logs_${LABEL}_${K}k/head80_gpu.csv.gz"
cp -p "$CF/recovery_1932/logs/pull_p2_${K}k_$LABEL.log" "$D/logs/" 2> /dev/null
cp -p "$CF/$RUN/s3_box_record.tsv" "$D/s3_box_record.tsv"
cat "$D/stop_${K}k.md"
echo "S3 record of the head of ${K}k:"; grep -E "/${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth$" "$CF/$RUN/s3_box_record.tsv"
grep -l -E "hf_[A-Za-z0-9]{20,}" -r "$D" && echo "ABORT: a token in the results" && exit 2
git -C "$W" status --short | head -n 30
