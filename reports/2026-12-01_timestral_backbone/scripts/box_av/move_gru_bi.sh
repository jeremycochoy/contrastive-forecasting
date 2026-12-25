#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 14:45 UTC: the GRU trainer is bound by one CPU core, cf-513bi has a fast
# CPU): the move of the GRU run (row 6) from cf-513bc to cf-513bi at its 60k save. In order:
#   1. wait for the stop on cf-513bc (stop_next_save.sh after the 60k save: supervise.log "stop file, end");
#   2. wait for the 60k pair in the S3 record of the bc puller, then the last sync of the bc losses CSVs and logs to elisa, and the stop
#      (by PID) of the bc puller, watch and end copy of the GRU; the elisa folder logs_box becomes logs_box_cf-513bc;
#   3. the losses CSVs of all parts (elisa) and the 60k pair (S3, seed_save_to_head_box.py) to cf-513bi, the stop state of a moved run;
#   4. resume_bb.sh bi (LOGSUF=bc PART=r8): check_resume_av.py, supervise.sh, the first steps (the event RESUME START);
#   5. the bi puller (STOPS 5 to 80, the optimizer files of 10k, 20k, 40k, 60k, 80k), watch_bi.sh, end_copy_bi.sh, and the bi
#      dispatcher of the 80k head and its 32,768 score (jobs_box2.sh). The 8,192 and 1,024 scores of 80k: the score queue.
#   setsid -f nohup bash move_gru_bi.sh >> logs/move_gru_bi.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru; R=$H/$RUN
BC="-p 41568 root@31.13.216.156"; BI="-p 41004 root@174.78.228.101"; REC=$CF/$RUN/s3_box_record.tsv
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) move_gru: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { ev "GRU MOVE ABORT: $*"; exit 2; }
have() { grep -q -E "/ckpt/${RUN}(_r[0-9]+)?_$1\.pth$" "$REC" 2> /dev/null; }
log "start: wait for the stop of the GRU on cf-513bc after its 60k save"
until [ "$(timeout 60 ssh -n $O $BC "grep -c 'stop file, end' $R/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 30; done
log "the trainer stopped: $(timeout 60 ssh -n $O $BC "tail -n 1 $R/logs/stop_next_save.log | cut -c1-160")"
until have 60k && have 60k_optimizer; do sleep 30; done
log "the 60k pair is in S3"
timeout 600 rsync -a --exclude='*.pth' -e "ssh -p 41568 $O" root@31.13.216.156:$R/checkpoints/ "$CF/$RUN/checkpoints/" || fail "no sync of the CSVs"
timeout 600 rsync -a -e "ssh -p 41568 $O" root@31.13.216.156:$R/logs/ "$CF/$RUN/logs_box/" || fail "no sync of the logs"
for p in $(pgrep -f 'pull_box_v2.sh|watch_bc.sh|end_copy_bc.sh'); do
  e=$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null); c=$(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null)
  { grep -q "^RUN=$RUN\$" <<< "$e" && grep -q '^LABEL=cf-513bc$' <<< "$e"; } || grep -q "^RUNS=$RUN\$" <<< "$e" || [[ "$c" == *"end_copy_bc.sh $RUN"* ]] || continue
  kill "$p" && log "stopped PID $p: ${c:0:60}"
done
mv "$CF/$RUN/logs_box" "$CF/$RUN/logs_box_cf-513bc" && mkdir -p "$CF/$RUN/logs_box"
timeout 60 ssh -n $O $BI "mkdir -p $R/checkpoints $R/logs $R/heads" || fail "no ssh to cf-513bi"
for f in "$CF/$RUN/checkpoints/${RUN}"*_losses.csv; do scp -q $O -P 41004 "$f" root@174.78.228.101:$R/checkpoints/ || fail "no copy of $f"; done
timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$RUN" root@174.78.228.101 41004 60 >> "$L/seed_cf-513bi.log" 2>&1
[ "$(timeout 60 ssh -n $O $BI "ls $R/checkpoints/ | grep -c -E '_60k(_optimizer)?\.pth\$'")" = 2 ] || fail "no 60k pair on cf-513bi"
timeout 60 ssh -n $O $BI "touch $R/stop; echo \"\$(date -u +%FT%TZ) supervise: the run comes from cf-513bc (its 60k pair from S3, the CSVs of its parts): stop file, end\" > $R/logs/supervise.log"
log "cf-513bi: the CSVs $(timeout 60 ssh -n $O $BI "ls $R/checkpoints/ | sed 's/$RUN//' | tr '\n' ' '")"
echo "$(date -u +%FT%TZ) runner: the GRU moves to cf-513bi from its 60k save (LOGSUF=bc PART=r8), move_gru_bi.sh" >> "$L/switch_$RUN.txt"
(cd "$W" && LOGSUF=bc PART=r8 bash resume_bb.sh "$RUN" bi "[row 6]" 3f352926 >> "$L/switch_$RUN.log" 2>&1) &
rs=$!
for i in $(seq 1 60); do grep -q 'step 6: the trainer PID' <(tail -n 5 "$L/switch_$RUN.log") && break; sleep 15; done
STOPS="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,60,80 --every-save --folder checkpoints" \
  MAX_HOURS=60 SLEEP=300 RUN=$RUN LABEL=cf-513bi ID=67544441 BOX=root@174.78.228.101 BOX_PORT=41004 CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
(cd "$W" && RUNS=$RUN setsid -f nohup bash watch_bi.sh >> "$L/watch_bi.log" 2>&1 < /dev/null)
(cd "$W" && setsid -f nohup bash end_copy_bi.sh "$RUN" >> "$L/end_copy_${RUN}_bi.log" 2>&1 < /dev/null)
echo "$(date -u +%FT%TZ) cf-513bi: no local copy. The 80k head of the GRU reads the Hub stream with the agent token, HEAD_LOOKAHEAD=4." > "$L/READY_cf-513bi"
(cd "$W" && BOX=root@174.78.228.101 PORT=41004 LABEL=cf-513bi GPUS="0" JOB_STOPS="80" SEED=0 RUNS="$RUN:0:32768:ts" RUN_STOPS="$RUN=80" \
  QUEUE="$RUN:80" PRIORITY="head:$RUN:80 score:$RUN:80:ts" setsid -f nohup bash jobs_box2.sh >> "$L/jobs_bi.log" 2>&1 < /dev/null)
log "bi helpers started: the puller, watch_bi.sh, end_copy_bi.sh, the dispatcher of the 80k head and its 32,768 score"
wait $rs
log "end (resume_bb.sh ended: $(tail -n 1 "$L/switch_$RUN.log" | cut -c1-120))"
