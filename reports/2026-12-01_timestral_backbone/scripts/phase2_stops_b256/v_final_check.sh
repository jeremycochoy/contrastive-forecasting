#!/bin/bash
# cf#513, 2026-12-16: the final check of cf-513v before its destroy (the order of the orchestrator of about 10:04 UTC: "run
# the S3 complete check of each run folder on cf-513v (head finals, eval folders, logs, records of all its runs since
# 2026-12-14), check the elisa copies"). cf-513v has no job (the runner stopped the phase-2 10k head at 10:04:43 UTC). In order:
#   1. a pull of all the files of cf-513v that are not .pth or .pt (the run folders of /workspace/cf513, gate2, head24_check,
#      p2_head_measure, stage2_check and the box logs) to $CF/box_archive/cf-513v_2026-12-16/;
#   2. s3_complete_check.py of each run folder (each backbone save, the optimizer files of the stops, each head final and
#      the elisa copy of each head final, the final files);
#   3. each file of step 1 against the elisa folder of its run ($CF/<run>/): a file with the same md5 there, or not.
#   bash v_final_check.sh > logs/v_final_check.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; A=$CF/box_archive/cf-513v_2026-12-16; PY=/home/jupyter/rnd/.venv/bin/python3
V=root@180.189.55.43; VP=27377; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box
XS="ssh -p $VP -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) v_final: $*"; }
log "start: $($XS -n $V "pgrep -c -f 'python3 .*/([t]rain|[t]rain_head|[s]core)[.]py ' || true") GPU jobs on cf-513v"
mkdir -p "$A"
for d in cf513 gate2 head24_check p2_head_measure stage2_check; do
  timeout 1800 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='*.part' --exclude='__pycache__' --exclude='code_*/' --exclude='gift_pretrain_index.json.gz' \
    -e "$XS" "$V:/workspace/$d/" "$A/$d/" < /dev/null && log "pull of /workspace/$d: $(find "$A/$d" -type f | wc -l) files, $(du -sm "$A/$d" | cut -f1) MB" || log "PULL FAILED: /workspace/$d"
done
timeout 300 rsync -a -e "$XS" "$V:/workspace/onstart.sh" "$V:/workspace/ports.log" "$V:/workspace/pip_install.log" "$A/" < /dev/null || log "PULL FAILED: the box logs"
declare -A STOPS=([timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth]="155" [timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k]="10 15"
  [timestral_w8192_align_cov_rep0_scratch_d2z80k]="0" [timestral_w8192_align_cov_rep0_d2z80k]="80" [timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k]="5 10")
for run in "${!STOPS[@]}"; do
  log "== $run: s3_complete_check.py --stops '${STOPS[$run]}' --keep-optimizer '${STOPS[$run]}'"
  timeout 1800 "$PY" "$S/s3_complete_check.py" "$run" "$V" "$VP" --stops "${STOPS[$run]}" --keep-optimizer "${STOPS[$run]}" 2>&1 | cut -c1-600
done
log "== the files of the archive against the elisa folder of their run (md5)"
for d in "$A"/cf513/timestral_*; do
  run=$(basename "$d"); n=0; same=0; miss=()
  declare -A have=()
  while read -r m _; do have[$m]=1; done < <(find "$CF/$run" -type f ! -name '*.pth' -print0 2> /dev/null | xargs -0 -r md5sum)
  while IFS= read -r -d '' f; do
    n=$((n + 1)); m=$(md5sum < "$f" | cut -c1-32)
    if [ -n "${have[$m]:-}" ]; then same=$((same + 1)); else miss+=("${f#$d/}"); fi
  done < <(find "$d" -type f -print0)
  log "$run: $same of $n files have a copy with the same md5 in $CF/$run; the others are only in the archive: ${miss[*]:-none}"
  unset have
done
log "end"
