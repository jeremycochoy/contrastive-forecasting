#!/bin/bash
# The work of the runner at a stop K of timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth on cf-513s (cf#513,
# run_contrastive_synth_brief.md): stop_synth.sh with this run, its control the synthetic L_align run
# (synth_stop_table.py --also), and the stop rule of the user: when the divergence test fails at 2 consecutive stops
# (from 50k on), the script says STOP RULE, and the runner ends the run at its next save (end_box.sh).
#   BOX=root@<ip> PORT=<port> bash stop_contrastive_synth.sh <K>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"
RUN=timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth; ALSO=timestral_w8192_align_rep1c_synth; CODE=5642826f
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone
D=$EXP/results/$RUN; L=$CF/$RUN; H=/workspace/cf513; S=$EXP/scripts/sigrege01
XS="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) stop ${K}k: $*"; }
if [ -z "${NO_PULL:-}" ]; then
timeout 1200 rsync -a --exclude='*.pth' -e "$XS" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null || log "pull of checkpoints failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null || log "pull of logs failed"
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null || log "pull of results failed"
timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null || log "pull of eval failed"
timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' \
  -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed"
fi   # NO_PULL=1: the trainer box is gone, and elisa has each of its files
for c in b4 b4_c1024; do
  [ -s "$L/eval/${K}k/${c}_$CODE/gift_eval_results/summary.txt" ] || { log "ABORT: no $c summary of ${K}k on elisa"; exit 2; }
done
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 1
python3 "$S/synth_stop_table.py" "$K" --run "$RUN" --also "$ALSO" > "$D/stop_${K}k.md"
for f in "$D"/stop_*k.md; do
  [ "$(basename "$f")" = "stop_${K}k.md" ] && continue
  git -C "$W" cat-file -e "HEAD:${f#"$W"/}" 2> /dev/null && git -C "$W" checkout HEAD -- "${f#"$W"/}"
done
cat "$D/stop_${K}k.md"
python3 - "$D/stop_${K}k.md" "$K" <<'PY'
import re
import sys
text, k = open(sys.argv[1]).read(), int(sys.argv[2])
m = re.search(r"^Divergence test .*?: (.*)\.$", text, re.M)
tests = dict(re.findall(r"(\d+)k: [+-][0-9.]+ against \d+k, (diverges|no divergence)", m.group(1))) if m else {}
stops = [50, 75, 160, 240, 320]
prev = [s for s in stops if s < k]
now, before = tests.get(str(k)), tests.get(str(prev[-1])) if prev else None
if now == "diverges":
    print(f"DIVERGENCE at {k}k" + (" and at the stop before it" if before == "diverges" else ""))
    if before == "diverges":
        print("STOP RULE of the user: 2 consecutive divergences: end the run at its next save (end_box.sh)")
else:
    print(f"no divergence at {k}k")
PY
echo "S3 record of ${K}k:"
grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$L/s3_box_record.tsv" || echo "  (none yet)"
git -C "$W" status --short | head -n 40
