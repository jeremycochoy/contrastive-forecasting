#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the GPU smoke test of each row of the queue at READY, before the first trainer of
# cf-513ax: "(20 steps, batch 64): no crash, a finite loss, the resolved args differ from those of the reference only in the change
# of the row and run_name (and data_root). A row that fails: tell me in one line and do not start it." The args part:
# args_check_ax.py (logs/args_check_ax.txt). This script: it waits for READY_cf-513ax and the 8 GPU test events; it copies the
# staged run folders (make_run_ax.sh, GPU 0 in run.env; the GPU of a smoke test comes from CUDA_VISIBLE_DEVICES) to
# /workspace/smoke_runs/ on the box; 8 workers (one for each GPU) take the rows of rows_ax.tsv in order (row 10 first: no
# torch.compile, the slowest) and run smoke_box.sh; smoke_ax.py gives the verdict of each row. Output: logs/smoke/<row>.*,
# logs/smoke_ax.txt (one line for each row), logs/SMOKE_DONE (the rows that pass), one event line.
#   setsid -f nohup bash smoke_ax.sh >> logs/smoke_ax.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ax; L=$W/logs; B=root@76.71.90.228; P=30302; LABEL=cf-513ax
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$P" "$B" "$@"; }
source "$W/lib_ax.sh"
log() { echo "$(date -u +%FT%TZ) smoke_ax: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
mkdir -p "$L/smoke"
log "start: wait for READY_$LABEL and the GPU tests"
until [ -s "$L/READY_$LABEL" ]; do grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { log "FAIL: COPY CHECK FAIL"; exit 2; }; sleep 20; done
until [ "$(grep -c "GPU TESTS f2c21236 on $LABEL" "$L/events.log" 2> /dev/null)" -ge 8 ]; do sleep 20; done
log "READY: $(cat "$L/READY_$LABEL"); GPU tests: $(grep "GPU TESTS f2c21236 on $LABEL" "$L/events.log" | cut -d' ' -f6- | paste -sd'|')"
[ "$(tail -n 1 "$L/args_check_ax.txt")" = "args_check_ax: PASS: 0 rows fail" ] || log "NOTE: args_check_ax.txt: $(tail -n 1 "$L/args_check_ax.txt")"
timeout 600 rsync -a -e "ssh -p $P $O" "$W/staged/" "$B:/workspace/smoke_runs/" < /dev/null || { log "FAIL: rsync of the staged folders"; exit 2; }
scp -q $O -P "$P" "$W/smoke_box.sh" "$B:/workspace/smoke_box.sh" || { log "FAIL: no copy of smoke_box.sh"; exit 2; }
ROWS=(10 $(grep -v '^#' "$W/rows_ax.tsv" | cut -f1 | grep -v -x 10))
echo 0 > "$L/smoke/next"; : > "$L/smoke_ax.txt"
worker() {  # GPU $1: the next row of ROWS until none is left
  local g=$1 i row run
  while :; do
    i=$(flock "$L/smoke/next" bash -c 'i=$(cat "$1"); echo $((i + 1)) > "$1"; echo "$i"' _ "$L/smoke/next")
    [ "$i" -lt "${#ROWS[@]}" ] || return 0
    row=${ROWS[$i]}; run=$(run_of "$row")
    log "GPU $g: row $row $run"
    T=1500 x "CUDA_VISIBLE_DEVICES=$g bash /workspace/smoke_box.sh /workspace/smoke_runs/$run/run.env /workspace/smoke/$run" > "$L/smoke/$row.log" 2>&1
    scp -q $O -P "$P" "$B:/workspace/smoke/$run/ckpt/${run}_losses.csv" "$L/smoke/$row.csv" 2> /dev/null
    scp -q $O -P "$P" "$B:/workspace/smoke/$run/train.log" "$L/smoke/$row.train.log" 2> /dev/null
    line=$(python3 "$W/smoke_ax.py" "$row" "$run" "$L/smoke/$row.log" "$L/smoke/$row.csv" 2>&1 | tail -n 1)
    echo "GPU $g $line" >> "$L/smoke_ax.txt"; log "GPU $g $line"
  done
}
for g in 0 1 2 3 4 5 6 7; do worker "$g" & sleep 2; done
wait
pass=$(grep -c ": PASS:" "$L/smoke_ax.txt"); fail=$(grep -c ": FAIL:" "$L/smoke_ax.txt")
grep ": PASS:" "$L/smoke_ax.txt" | sed -E 's/^GPU [0-9]+ row ([^ ]+) .*/\1/' > "$L/SMOKE_DONE"
ev "SMOKE TESTS $LABEL: $pass PASS, $fail FAIL of ${#ROWS[@]} rows (20 steps, batch 64; args check: $(tail -n 1 "$L/args_check_ax.txt"))$( [ "$fail" -gt 0 ] && echo "; FAIL: $(grep ': FAIL:' "$L/smoke_ax.txt" | cut -c1-300 | paste -sd'|')")"
log "end"
