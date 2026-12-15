#!/bin/bash
# cf#513, 2026-12-15: the measure of a phase-2 head on cf-513v (RTX 5090), step 5 of run_recovery_after_crash_brief.md:
# the head of the phase-2 5k save (256 rows, D2Z 15k, the frozen pass at window 32,768): its peak GPU memory and its
# steps a second, before the phase-2 10k save. In order:
#   1. the phase-2 run folder (box_train/<P2>) to cf-513v, with the md5 of the tree on both sides (the heads of phase 2
#      use it later);
#   2. wait for the whole 5k save of phase 2 on cf-513ah (its optimizer file, then 20 s);
#   3. the 5k pair from S3 to cf-513v (seed_save_to_head_box.py --wait), the same md5 on both boxes;
#   4. on cf-513v, in /workspace/p2_head_measure (not in the run folder): train_head.py of code_3c5e53e4 when its copy
#      has MATCH, else of code_384eda78 (the same train_head.py, model.py, kernels.py and data.py: only train.py differs),
#      through head_lookahead.py (HEAD_LOOKAHEAD of run.env), the Hub token of run.env, HEAD_THREADS, the HEAD_FLAGS of
#      run.env, --log-every 50, no save before the stop; nvidia-smi each second;
#   5. after MEASURE_S seconds: stop the head (its PID only), then the numbers.
# The token goes from its root-only file to the environment of the head only: never to a log.
#   setsid -f nohup bash p2_head_measure_v.sh >> $CF/recovery_1932/logs/p2_head_measure_v.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
AH=root@182.165.181.89; AHP=40006; V=root@180.189.55.43; VP=27377; MEASURE_S="${MEASURE_S:-600}"; K=5
M=/workspace/p2_head_measure; L=$CF/recovery_1932/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$AHP" "$AH" "$@"; }
xv() { timeout "${T:-120}" ssh -n $O -p "$VP" "$V" "$@"; }
log() { echo "$(date -u +%FT%TZ) p2_head_measure: $*"; }
fail() { log "ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
log "start: the head of the phase-2 ${K}k save on cf-513v, a measure of $MEASURE_S s"
# 1. the run folder
if [ "$(xv "[ -e $H/$P2/run.env ] && echo yes")" != yes ]; then
  timeout 600 rsync -a -e "ssh -p $VP $O" "$CF/box_train/$P2/" "$V:$H/$P2/" < /dev/null || fail "rsync of the run folder"
fi
a=$(cd "$CF/box_train/$P2" && bash -c "$SUMS"); b=$(xv "cd $H/$P2 && find . -path ./checkpoints -prune -o -path ./logs -prune -o -path ./heads -prune -o -path ./eval -prune -o -path ./results -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H/$P2 on cf-513v: md5 MISMATCH $a $b"
log "$H/$P2 on cf-513v: md5 match $a"
# 2. the whole save on cf-513ah
f=$H/$P2/checkpoints/${P2}_${K}k.pth
until xa "[ -s ${f%.pth}_optimizer.pth ]"; do sleep 20; done
sleep 20
log "the ${K}k save of phase 2 is whole on cf-513ah"
# 3. the pair to cf-513v from S3 (the puller of the trainer copies it; a pipe through elisa was too slow: at 19:56 UTC
#    cf-513ah closed the link after 2.5 min): seed_save_to_head_box.py --wait, each ETag checked
xv "mkdir -p $H/$P2/checkpoints $M/checkpoints"
timeout 3600 /home/jupyter/rnd/.venv/bin/python3 "$CF/runner/seed_save_to_head_box.py" "$P2" "$V" "$VP" "$K" --wait 2>&1 | tail -n 1 \
  | sed "s/^/$(date -u +%FT%TZ) p2_head_measure: /"
ma=$(xa "md5sum $f" | cut -c1-32); mv_=$(xv "md5sum $f" | cut -c1-32)
[ -n "$ma" ] && [ "$ma" = "$mv_" ] || fail "the md5 of the backbone: cf-513ah $ma cf-513v $mv_"
log "the ${K}k backbone on cf-513v: md5 $ma on both boxes"
# 4. the head
code=/workspace/cf513/code_384eda78
grep -q " MATCH" "$CF/phase2/logs/code_3c5e53e4_cf-513v.log" 2> /dev/null && ! grep -q MISMATCH "$CF/phase2/logs/code_3c5e53e4_cf-513v.log" \
  && code=/workspace/cf513/code_3c5e53e4
log "the head code: $code"
xv "nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; pgrep -af 'python3 .*/(train|train_head|score)[.]py' | grep -v pgrep | cut -c1-160 || echo 'no GPU job'" | sed 's/^/  before: /'
scp -q -P "$VP" $O "$CF/recovery_1932/p2_head_measure_box.sh" "$V:$M/start_head.sh" || fail "no copy of start_head.sh"
xv "bash $M/start_head.sh $M $H/$P2 $code $f $K" | sed 's/^/  started: /'
log "the head started on cf-513v ($code), a measure of $MEASURE_S s"
end=$(( $(date +%s) + MEASURE_S ))
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 60
  xv "pgrep -F $M/head.pid > /dev/null" || { log "the head ended before the end of the measure"; break; }
  log "$(xv "grep -E '^\[ *[0-9]+\]' $M/head.log | tail -n 1 | cut -c1-120; awk -F', ' '{if (\$3 > m) m = \$3} END {print \"peak memory \" m \" MiB\"}' $M/gpu.csv" | paste -sd' ')"
done
# 5. the stop and the numbers
xv "kill \$(cat $M/head.pid) 2> /dev/null; sleep 5; kill \$(cat $M/smi.pid) 2> /dev/null; sleep 2; pgrep -F $M/head.pid > /dev/null && echo 'the head runs' || echo 'the head stopped'"
mkdir -p "$L/p2_head_measure_v"
scp -q -P "$VP" $O "$V:$M/head.log" "$V:$M/gpu.csv" "$L/p2_head_measure_v/" || log "no copy of head.log and gpu.csv"
log "train_head lines: $(grep -c -E '^\[ *[0-9]+\]' "$L/p2_head_measure_v/head.log") ($(grep -E '^\[ *[0-9]+\]' "$L/p2_head_measure_v/head.log" | tail -n 1 | cut -c1-120))"
awk -F', ' 'NF >= 4 {n++; u += $2; if ($3 > m) m = $3; t = $4} END {printf "nvidia-smi: %d samples, GPU use mean %.1f %%, peak memory used %d of %d MiB\n", n, u / n, m, t}' "$L/p2_head_measure_v/gpu.csv" | sed "s/^/$(date -u +%FT%TZ) p2_head_measure: /"
log "end"
