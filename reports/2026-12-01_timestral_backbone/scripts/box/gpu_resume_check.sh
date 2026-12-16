#!/bin/bash
# The GPU resume check of a run of cf#513 (run_stage2_brief.md, check 1), on its box, before the run. In a scratch folder:
#   A: the command of the run with a scratch name, --steps 200 --warmup 50 and one save at step 100, with no stop;
#   B: the same command and another name, stopped right after its save at step 100 (SIGTERM, as stop_at.sh does);
#   B2: the same command as B with --resume of that save: it trains the steps 101 to 200.
#   A2: A again, and B3: B2 again (a second resume from the same save).
# Then resume_compare.py: A against B2 (the check of the brief), and the checks that can pass by design: A = A2 (the
# run with no stop repeats), the save of A at step 100 = the save of B at step 100, and B2 = B3 (the resume repeats).
# A resumed run reads a new stream (data.py: the seed [seed, position]), thus A and B2 read other batches after step
# 100. The log of B2 must have the line "the GPU generator continues from the save". At the end the folder goes away.
#   bash gpu_resume_check.sh <run folder>      (on the box; it reads FLAGS and CODE of run.env)
set -uo pipefail
R="${1:?}"; source "$R/run.env"; cd "$R" || exit 2; mkdir -p "$R/logs/gpu_resume_check"
D=/workspace/rcheck; rm -rf "$D"; mkdir -p "$D"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS OPENBLAS_NUM_THREADS=$TRAIN_THREADS
base=$(sed -E 's/--run-name [^ ]+//' <<< "$FLAGS")
cmd() { python3 "$CODE/train.py" $base --steps 200 --warmup 50 --save-at 100 --save-every 1000000 --save-dir "$D" --log-every 20 "$@"; }
log() { echo "$(date -u +%FT%TZ) check: $*"; }
log "A: 200 steps with no stop"; (cd "$D" && cmd --run-name rchk_a > "$D/a.log" 2>&1); log "A: exit code $?"
log "A2: A again"; (cd "$D" && cmd --run-name rchk_c > "$D/a2.log" 2>&1); log "A2: exit code $?"
log "B: the same command, stopped after its save at step 100"
(cd "$D" && cmd --run-name rchk_b > "$D/b.log" 2>&1) & 
until [ -s "$D/rchk_b_0k_optimizer.pth" ]; do sleep 2; done
sleep 8   # the save of the optimizer file ends
p=$(pgrep -f -- "--run-name rchk_b( |\$)" | head -1); kill -TERM "$p"; wait
log "B: stopped by SIGTERM after the save of step 100 (last row: $(tail -n 1 "$D"/rchk_b_losses.csv | cut -d, -f1))"
log "B2: --resume $D/rchk_b_0k.pth"; (cd "$D" && cmd --run-name rchk_b --resume "$D/rchk_b_0k.pth" > "$D/b2.log" 2>&1); log "B2: exit code $?"
log "B3: the same resume again"; (cd "$D" && cmd --run-name rchk_b --resume "$D/rchk_b_0k.pth" > "$D/b3.log" 2>&1); log "B3: exit code $?"
grep -E "resumed|GPU generator|starts at step" "$D/b2.log" "$D/b3.log"
python3 "$R/resume_compare.py" "$D"; rc=$?
ls -la "$D" | awk '{print $5, $9}'
cp "$D"/*.log "$D"/*_losses.csv "$R/logs/gpu_resume_check/"
rm -rf "$D"; log "the scratch folder is deleted"
exit $rc
