#!/bin/bash
# cf#513, 2026-12-22: smoke_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change. v2 (14:1x UTC): only the rows with no claim at READY (below).
# cf#513, 2026-12-22 (run_ablation_brief.md): the GPU smoke test of each row of the queue at READY, before the first trainer of
# cf-513az: "(20 steps, batch 64): no crash, a finite loss, the resolved args differ from those of the reference only in the change
# of the row and run_name (and data_root). A row that fails: tell me in one line and do not start it." The args part:
# args_check_az.py (logs/args_check_az.txt). This script: it waits for READY_cf-513az and the 8 GPU test events; it copies the
# staged run folders (make_run_az.sh, GPU 0 in run.env; the GPU of a smoke test comes from CUDA_VISIBLE_DEVICES) to
# /workspace/smoke_runs/ on the box; 8 workers (one for each GPU) take the rows of rows_az.tsv in order (row 10 first: no
# torch.compile, the slowest) and run smoke_box.sh; smoke_az.py gives the verdict of each row. Output: logs/smoke/<row>.*,
# logs/smoke_az.txt (one line for each row), logs/SMOKE_DONE (the rows that pass), one event line.
#   setsid -f nohup bash smoke_az.sh >> logs/smoke_az.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; B=root@173.33.226.238; P=22789; LABEL=cf-513az
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$P" "$B" "$@"; }
source "$W/lib_az.sh"
log() { echo "$(date -u +%FT%TZ) smoke_az: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
mkdir -p "$L/smoke"
log "start: wait for READY_$LABEL and the GPU tests"
until [ -s "$L/READY_$LABEL" ]; do grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { log "FAIL: COPY CHECK FAIL"; exit 2; }; sleep 20; done
until [ "$(grep -c "GPU TESTS f2c21236 on $LABEL" "$L/events.log" 2> /dev/null)" -ge 8 ]; do sleep 20; done
log "READY: $(cat "$L/READY_$LABEL"); GPU tests: $(grep "GPU TESTS f2c21236 on $LABEL" "$L/events.log" | cut -d' ' -f6- | paste -sd'|')"
[ "$(tail -n 1 "$L/args_check_az.txt")" = "args_check_az: PASS: 0 rows fail" ] || log "NOTE: args_check_az.txt: $(tail -n 1 "$L/args_check_az.txt")"
timeout 600 rsync -a -e "ssh -p $P $O" "$W/staged/" "$B:/workspace/smoke_runs/" < /dev/null || { log "FAIL: rsync of the staged folders"; exit 2; }
scp -q $O -P "$P" "$W/smoke_box.sh" "$B:/workspace/smoke_box.sh" || { log "FAIL: no copy of smoke_box.sh"; exit 2; }
# v2 (cf-513az, 14:1x UTC): only the rows of the queue at READY: the rows with no claim in ablation_claims/ (the 16 other rows train on
# cf-513ax and cf-513ba, which ran their smoke tests; the orchestrator: the 10k heads wait for cf-513az). Row 10 first if it is open.
Q=$CF/ablation_claims
ROWS=(); for r in 10 $(grep -v '^#' "$W/rows_az.tsv" | cut -f1 | grep -v -x 10); do [ -d "$Q/$(run_of "$r")" ] || ROWS+=("$r"); done
log "rows of the queue at READY (no claim): ${ROWS[*]}"
[ "${#ROWS[@]}" -gt 0 ] || { echo "none" > "$L/SMOKE_DONE"; ev "SMOKE TESTS $LABEL: no open row at READY"; exit 0; }
echo 0 > "$L/smoke/next"; : > "$L/smoke_az.txt"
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
    line=$(python3 "$W/smoke_az.py" "$row" "$run" "$L/smoke/$row.log" "$L/smoke/$row.csv" 2>&1 | tail -n 1)
    echo "GPU $g $line" >> "$L/smoke_az.txt"; log "GPU $g $line"
  done
}
for g in 0 1 2 3 4 5 6 7; do worker "$g" & sleep 2; done
wait
pass=$(grep -c ": PASS:" "$L/smoke_az.txt"); fail=$(grep -c ": FAIL:" "$L/smoke_az.txt")
grep ": PASS:" "$L/smoke_az.txt" | sed -E 's/^GPU [0-9]+ row ([^ ]+) .*/\1/' > "$L/SMOKE_DONE"
ev "SMOKE TESTS $LABEL: $pass PASS, $fail FAIL of ${#ROWS[@]} rows (20 steps, batch 64; args check: $(tail -n 1 "$L/args_check_az.txt"))$( [ "$fail" -gt 0 ] && echo "; FAIL: $(grep ': FAIL:' "$L/smoke_az.txt" | cut -c1-300 | paste -sd'|')")"
log "end"
