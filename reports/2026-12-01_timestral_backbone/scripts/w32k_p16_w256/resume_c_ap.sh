#!/bin/bash
# cf#513, 2026-12-17 (option 1 of the orchestrator, about 21:33 UTC): run C resumes from its 50k pair on GPU 1 of cf-513ap, after
# the failure of GPU 1 of cf-513an (about 20:32 UTC; the trainer of C hung at step 50,200). In order:
#   1. wait for READY_cf-513ap (the check of the local copy); the code e2c14843 on the box with the md5 of elisa;
#   2. the run folder box_train_ap/<run C> (run.env: the trainer on GPU 1) to the box, md5 of the tree on both sides;
#   3. the 50k pair from S3 to checkpoints/ (seed_save_to_head_box.py, each ETag checked);
#   4. GPU 1 is free; supervise.sh (it finds the 50k pair: run.sh <50k save>, thus train.py --resume) and stop_at.sh; the elisa
#      puller with its own stop file and log (the puller of cf-513an has a stop file);
#   5. train_sampler.sh on GPU 1 with the new losses CSV <run>_r2_losses.csv; the line "resumed ... at step 50000";
#   6. at 700 rows: first_steps.py (rate, GPU use, peak), the event RESUME START; the rows check: steps 50,001 to 50,200 against
#      the losses CSV of cf-513an (the rows of the data, mixup, ema_tau and rep_w equal; the loss close);
#   7. at the first save of the resume (55k): first_save_check.py, the event RESUME SAVE CHECK.
#   setsid -f nohup bash resume_c_ap.sh >> logs/resume_c_ap.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k; R=$H/$RUN; G=1
B=root@71.185.123.229; BP=40653; ID=66480955; LABEL=cf-513ap; PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) resume_c_ap: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "RESUME ABORT run C on $LABEL: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
end=$(( $(date +%s) + 4 * 3600 ))
until [ -s "$L/READY_$LABEL" ]; do
  grep -q "COPY CHECK FAIL $LABEL" "$L/events.log" 2> /dev/null && fail "the check of the local copy failed"
  [ "$(date +%s)" -lt "$end" ] || fail "no READY_$LABEL after 4 h"
  sleep 20
done
log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
a=$(cd "$CF/code_e2c14843" && bash -c "$SUMS"); b=$(xa "cd $H/code_e2c14843 && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "code_e2c14843 md5 MISMATCH elisa $a box $b"
log "code_e2c14843 md5 match $a"
xa "[ ! -e $R ]" || fail "$R exists on the box"
timeout 600 rsync -a -e "ssh -p $BP $O" "$CF/box_train_ap/$RUN/" "$B:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train_ap/$RUN" && bash -c "$SUMS"); b=$(xa "cd $R && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$R md5 MISMATCH $a $b"
log "$R md5 match $a (box_train_ap: the trainer on GPU 1)"
timeout 1800 "$PY" "$CF/runner/seed_save_to_head_box.py" "$RUN" "$B" "$BP" 50 >> "$L/seed_$LABEL.log" 2>&1 || fail "the seed of the 50k pair"
pair=$(xa "ls -l $R/checkpoints/" | grep -E "_50k(_optimizer)?\.pth$" | awk '{print $5, $NF}' | paste -sd' ')
log "the 50k pair on the box: $pair"
got=$(xa "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$CODE\"")
[ "$got" = "$G|$H/code_e2c14843" ] || fail "run.env on the box: $got"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G is not free: $used"
xa "echo 'run $RUN code e2c14843 $(date -u +%FT%TZ) (resume_c_ap.sh: the resume of run C from its 50k pair)' > $H/setup_done_$RUN"
xa "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
sleep 3
log "supervise.sh and stop_at.sh started: $(xa "for p in \$(pgrep -f '^bash (supervise|stop_at)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')"
STOPS="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,60,80 --every-save --folder checkpoints" \
  MAX_HOURS=30 SLEEP=300 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$B BOX_PORT=$BP CF=$CF STOP_FILE=$CF/logs/stop_pull_${RUN}_ap \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}_ap.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}_ap.log, stop file stop_pull_${RUN}_ap)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $BP $B" "$RUN (the resume from 50k)" "" >> "$CF/boxes.tsv"
CSV=$R/checkpoints/${RUN}_r2_losses.csv
scp -q -P "$BP" $O "$W/train_sampler.sh" "$B:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $CSV $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID"
sleep 60
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^CUDA_VISIBLE_DEVICES='; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G 1" ] || fail "the trainer does not run on GPU $G: $gpu"
log "the trainer PID $pid on GPU $G"
for i in $(seq 1 40); do xa "grep -q '^resumed ' $R/logs/train.log" && break; sleep 15; done
xa "grep -m 1 'run.sh: python3' $R/logs/train.log; grep -m 1 ' parameters, ' $R/logs/train.log; grep -m 1 '^resumed ' $R/logs/train.log; grep -m 1 'supervise: start' $R/logs/supervise.log" > "$L/resume_checks_$RUN.txt"
grep -q -E "^resumed .*_50k\.pth at step 50000$" "$L/resume_checks_$RUN.txt" || fail "no line 'resumed ... _50k.pth at step 50000': $(paste -sd'|' "$L/resume_checks_$RUN.txt" | cut -c1-300)"
grep -q -E -- "--resume $R/checkpoints/${RUN}_50k\.pth" "$L/resume_checks_$RUN.txt" || fail "run.sh has no --resume of the 50k save"
log "the resume line: $(grep -m 1 '^resumed ' "$L/resume_checks_$RUN.txt")"
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  xa "kill -0 $pid" || fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-400)"
  sleep 30
done
D=$L/first_steps_${RUN}_resume; mkdir -p "$D"
scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$B:$CSV" "$D/" || fail "no copy of the samples"
python3 "$W/first_steps.py" "$D/first_rows.tsv" "$D/first_gpu.csv" "$D/first_cpu.tsv" "$D/train.log" > "$D/first_steps.txt"
python3 - "$D/${RUN}_r2_losses.csv" "$CF/$RUN/checkpoints/${RUN}_losses.csv" > "$D/resume_rows_check.txt" <<'PY'
import csv, sys
new = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[1]))}
old = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[2]))}
steps = sorted(s for s in new if s in old)
print(f"the resume: first step {min(new)}; steps of cf-513an after the 50k save: {min(s for s in old if s > 50000)} to {max(old)}; "
      f"common steps: {steps[0] if steps else '-'} to {steps[-1] if steps else '-'} ({len(steps)})")
same = ("hf_rows_consumed", "synth_rows_consumed", "mixup_applied", "ema_tau", "rep_w")
bad = {k: sum(1 for s in steps if new[s][k] != old[s][k]) for k in same}
for k in same:
    print(f"{k}: equal at {len(steps) - bad[k]} of {len(steps)} steps")
d = [abs(float(new[s]["loss"]) - float(old[s]["loss"])) / abs(float(old[s]["loss"])) for s in steps]
if d:
    print(f"loss: relative difference median {sorted(d)[len(d) // 2]:.2e}, largest {max(d):.2e}")
print("PASS: the resume reads the same rows" if steps and not any(bad.values()) and min(new) == 50001 else "FAIL")
PY
log "the rows check: $(paste -sd'|' "$D/resume_rows_check.txt" | cut -c1-500)"
ev "RESUME START run C on $LABEL GPU $G from its 50k pair (train.py --resume, files ${RUN}_r2_*): $(grep -E '^(rate from|GPU use|peak)' "$D/first_steps.txt" | paste -sd';'); rows check: $(tail -n 1 "$D/resume_rows_check.txt"); steps 50,001-50,200 of cf-513an lost"
xa "ls $R/checkpoints/" > /dev/null
for i in $(seq 1 160); do xa "ls $R/checkpoints/ | grep -q -E '^${RUN}_r2_55k_optimizer[.]pth\$'" && break; sleep 30; done
sleep 20
scp -q -P "$BP" $O "$W/first_save_check.py" "$B:$R/first_save_check.py" || fail "no copy of first_save_check.py"
T=600 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 first_save_check.py \$CODE checkpoints/${RUN}_r2_55k.pth checkpoints/${RUN}_r2_55k_optimizer.pth -- \$FLAGS" > "$D/first_save_check_55k.txt" 2>&1
ev "RESUME SAVE CHECK run C (the 55k save of the resume): $(paste -sd';' "$D/first_save_check_55k.txt" | cut -c1-300)"
log "end"
