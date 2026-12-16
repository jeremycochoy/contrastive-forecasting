#!/bin/bash
# cf#513, 2026-12-15: the head of the phase-2 80k save on cf-513ah, the final plan of the orchestrator (about 20:35 UTC,
# on the words of the user of 20:25 to 20:34 UTC): heads at 80k only; the recipe of the run: train_head.py of
# code_3c5e53e4 (the same train_head.py as 384eda78), 256 rows (the default) of 32,768 values, --covariates, resblock,
# D2Z over 15,000 steps, the default seed; the local copy /workspace/gift (data.py of 3c5e53e4 = that of fa01ce5e, whose
# head stream of the local copy equals the Hub stream); alone on the GPU, right after the trainer ends; its saves stay
# for a resume; then its 3 scores (score.env: 32,768, 8,192 and 1,024). In order:
#   1. wait for the end of the trainer (supervise.log "stop file, end", no train.py) and for the 80k pair in S3 (the
#      record of the puller of the trainer);
#   2. run.env of the run on the box: HEAD_FLAGS gets --data-root /workspace/gift, HEAD_LOOKAHEAD gets empty (the local
#      copy); the old and the new lines go to this log. No other head flag changes;
#   3. no other job on the GPU of the box;
#   4. head80_sampler.sh on the box (nvidia-smi each second, the rows of the head losses CSV each 5 s), then
#      follow_heads.sh with STOPS=80 and score_loop.sh of the run;
#   5. the head log must say "256 windows of 32768 values";
#   6. the elisa puller pull_head_box_v2.sh 80 (LABEL cf-513ah, SHA 3c5e53e4, LABELS "b4 b4_c8192 b4_c1024");
#   7. at 600 rows of the CSV or more: the step rate near step 300 (the rows of the CSV against the time: the CSV is
#      written each 8 KiB, about 200 rows) and the peak GPU memory to step 300 and to that time.
# A failure prints ABORT and ends the script.
#   setsid -f nohup bash p2_head80_ah.sh >> $CF/recovery_1932/logs/p2_head80_ah.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; R=$H/$P2
AH=root@182.165.181.89; AHP=40006; LABEL=cf-513ah; L=$CF/recovery_1932/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$AHP" "$AH" "$@"; }
log() { echo "$(date -u +%FT%TZ) p2_head80: $*"; }
fail() { log "ABORT: $*"; exit 2; }
log "start: wait for the end of the trainer of $P2 on $LABEL and for its 80k pair in S3"
# 1. the end of the trainer and the 80k pair in S3
until grep -q -E "/${P2}_(r[0-9]+_)?80k_optimizer\.pth$" "$CF/$P2/s3_box_record.tsv" 2> /dev/null \
      && grep -q -E "/${P2}_(r[0-9]+_)?80k\.pth$" "$CF/$P2/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
log "the 80k pair of $P2 is in S3"
until [ "$(xa "grep -c 'stop file, end' $R/logs/supervise.log; pgrep -c -f 'python3 .*/[t]rain[.]py ' || true" | paste -sd' ')" = "1 0" ]; do sleep 30; done
log "the trainer ended: $(xa "tail -n 2 $R/logs/supervise.log | paste -sd'|'; grep -E '^\[ *80000\]' $R/logs/train.log | tail -n 1 | cut -c1-90")"
# 2. run.env: the local copy for the head
log "run.env before: $(xa "grep -E '^HEAD_(FLAGS|LOOKAHEAD|CODE)=' $R/run.env | paste -sd' '")"
xa "cd $R && cp -p run.env run.env.before_head80 && sed -i -e 's#^HEAD_FLAGS=.*#HEAD_FLAGS=\"--covariates --data-root /workspace/gift --schedule linear --steps 15000\"#' -e 's#^HEAD_LOOKAHEAD=.*#HEAD_LOOKAHEAD=#' run.env" \
  || fail "the edit of run.env"
got=$(xa "cd $R && source run.env && source score.env && echo \"\$HEAD_FLAGS|\$HEAD_LOOKAHEAD|\$HEAD_CODE|\$SCORE_CODE|\$CONTEXTS|\$MAX_HEADS\"")
log "run.env after: $got"
[ "$got" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000||$H/code_3c5e53e4|$H/code_3c5e53e4|full 8192 1024|1" ] \
  || fail "run.env and score.env on the box: $got"
# 3. the GPU alone
busy=$(xa "pgrep -af 'python3 .*/([t]rain|[t]rain_head|[s]core)[.]py ' | cut -c1-120; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
[ "$(tail -n 1 <<< "$busy")" -lt 1000 ] && [ "$(wc -l <<< "$busy")" = 1 ] || fail "the GPU of $LABEL is not free: $(paste -sd'|' <<< "$busy")"
log "the GPU of $LABEL is free ($(tail -n 1 <<< "$busy") MiB used)"
# 4. the sampler, the follower and the score loop
save=$(xa "ls $R/checkpoints/ | grep -E '^${P2}(_r[0-9]+)?_80k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
[ -n "$save" ] || fail "no whole 80k save in $R/checkpoints"
csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
scp -q -P "$AHP" $O "$CF/recovery_1932/head80_sampler.sh" "$AH:$R/head80_sampler.sh" || fail "no copy of head80_sampler.sh"
xa "cd $R && mkdir -p logs heads && (setsid -f nohup bash head80_sampler.sh $R $csv $final >> logs/head80_sampler.log 2>&1 < /dev/null) \
  && (STOPS=80 setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) \
  && { for p in \$(pgrep -f '^bash score_loop[.]sh'); do readlink /proc/\$p/cwd; done | grep -q -x $R || (setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); } \
  && sleep 30 && tail -n 3 logs/follow_heads.log" | sed "s/^/$(date -u +%FT%TZ) p2_head80: on $LABEL: /"
# 5. the head log
seen=""; for i in $(seq 1 40); do
  seen=$(xa "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_80k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
done
[ "${seen#* steps of }" = "256 windows of 32768 values" ] || fail "the head log says '${seen:-nothing in 10 min}', not '256 windows of 32768 values'"
log "the head trains: $seen (save $save)"
# 6. the elisa puller of the stop
(cd "$CF/runner" && BOX=$AH PORT=$AHP RUN=$P2 LABEL=$LABEL SHA=3c5e53e4 LABELS="b4 b4_c8192 b4_c1024" \
  setsid -f nohup bash pull_head_box_v2.sh 80 >> "$L/pull_p2_80k_$LABEL.log" 2>&1 < /dev/null)
log "the elisa puller of 80k started (log pull_p2_80k_$LABEL.log)"
# 7. the rate near step 300 and the peak memory
until [ "$(xa "tail -n 1 $R/logs/head80_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do sleep 30; done
mkdir -p "$L/p2_head80_ah"
scp -q -P "$AHP" $O "$AH:$R/logs/head80_rows.tsv" "$AH:$R/logs/head80_gpu.csv" "$L/p2_head80_ah/" || fail "no copy of the samples"
python3 - "$L/p2_head80_ah/head80_rows.tsv" "$L/p2_head80_ah/head80_gpu.csv" << 'EOF' | sed "s/^/$(date -u +%FT%TZ) p2_head80: /"
import datetime
import sys
rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 2]
change = [(t, n - 1) for (t, n), (_, m) in zip(rows[1:], rows) if n != m]   # the times of the writes: (time, steps)
before = [c for c in change if c[1] < 300][-1:] or [(rows[0][0], 0)]
after = [c for c in change if c[1] >= 300][:1]
(t0, s0), (t1, s1) = before[0], after[0]
gpu = []
for line in open(sys.argv[2]):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 4 and p[2].isdigit():
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        gpu.append((t, int(p[1]), int(p[2]), int(p[3])))
to300 = [g for g in gpu if g[0] <= t1]
print(f"rate near step 300: {(s1 - s0) / (t1 - t0):.2f} steps/s (steps {s0} to {s1} of the CSV, {t1 - t0} s)")
print(f"peak GPU memory to step {s1}: {max(g[2] for g in to300)} of {gpu[0][3]} MiB; to now ({rows[-1][1] - 1} steps): "
      f"{max(g[2] for g in gpu)} MiB; GPU use mean {sum(g[1] for g in to300) / len(to300):.1f} % to step {s1}")
EOF
log "end of the start: the head trains; follow_heads.sh writes heads/80k.done at its end, then score_loop.sh makes the 3 scores"
