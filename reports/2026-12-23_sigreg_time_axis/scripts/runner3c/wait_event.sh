#!/bin/bash
# cf#528: the foreground wait of the runner. It prints the new lines of the box events.log and of logs/events_elisa.log (after
# the line counts of the last call), and waits up to SECONDS_MAX (540) for a new line that matches UNTIL (an extended regex;
# default: each new line). Then a status line: the trainer step and rate, the GPU use, the jobs of the 2 GPUs, the copies.
#   UNTIL='ALARM|END|FAILED' bash wait_event.sh [seconds]
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k
B=root@91.226.144.238; P=40322; H=/workspace/cf528/$RUN; D=/home/jupyter/cf_runs/cf-528/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xb() { timeout 90 ssh -n $O -p "$P" "$B" "$@"; }
MAX=${1:-540}; UNTIL=${UNTIL:-.}
S=$W/logs/wait_state; touch "$S"
nb=$(sed -n 1p "$S"); ne=$(sed -n 2p "$S"); nb=${nb:-0}; ne=${ne:-0}
end=$(( $(date +%s) + MAX )); out=""
while :; do
  new_b=$(xb "tail -n +$((nb + 1)) $H/logs/events.log 2> /dev/null")
  new_e=$(tail -n +$((ne + 1)) "$W/logs/events_elisa.log" 2> /dev/null)
  if [ -n "$new_b$new_e" ]; then
    out=$(printf '%s\n%s\n%s\n' "$out" "$(sed '/^$/d; s/^/box: /' <<< "$new_b")" "$(sed '/^$/d; s/^/elisa: /' <<< "$new_e")")
    nb=$((nb + $(grep -c . <<< "$new_b"))); ne=$((ne + $(grep -c . <<< "$new_e")))
    printf '%s\n%s\n' "$nb" "$ne" > "$S"
    grep -q -E -- "$UNTIL" <<< "$new_b$new_e" && break
  fi
  [ "$(date +%s)" -lt "$end" ] || break
  sleep 30
done
sed '/^$/d' <<< "$out"
st=$(xb "cd $H 2> /dev/null && echo \"step \$(tail -n 1 checkpoints/${RUN}_losses.csv 2> /dev/null | cut -d, -f1) \$(grep -E '^\[ *[0-9]+\] loss=' logs/train.log 2> /dev/null | tail -n 1 | grep -o -E 'loss=[0-9.na-]+|[0-9.]+ steps/s' | paste -sd' ')\"; echo \"GPU0 \$(cat logs/gpu0.job 2> /dev/null || echo free) | GPU1 \$(cat logs/gpu1.job 2> /dev/null || echo free) | jobs_box.sh \$(pgrep -c -f '^bash jobs_box[.]sh')\"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd' '; date -u +%H:%M:%SZ")
echo "status: $(paste -sd'|' <<< "$st"); elisa: $(wc -l < "$D/md5_record.tsv" 2> /dev/null || echo 0) .pth, $(wc -l < "$D/s3_record.tsv" 2> /dev/null || echo 0) in S3"
