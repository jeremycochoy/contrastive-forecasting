#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 12:25 UTC, as the user asked): the switch of one trainer of cf-513av at its
# next save. The order: "For [F] and for [F+Lrep], each at its own next save: stop the trainer right after that save and resume it with
# the code 1bf9dba2 and the same FLAGS, plus the 5 muP flags. If the local copy is READY by then, resume with --data-root
# /workspace/gift (the same draws as the Hub stream); else stay on the stream. For [BN]: stay on f2c21236, but if its data wait stays
# above 20 % after the copy, resume it at its next save with --data-root /workspace/gift. Write the switch steps and times in the
# records, and send me one line after each resume with the rate and the data wait." resume_rep1c_ar.sh of box_ar with these steps:
#   0. logs/HOLD_gpu<G>: the dispatcher gives no job to the GPU of the trainer (the file stays to the end of the trainer at 80k);
#   1. stop_next_save.sh in the run folder on the box: at the next save whose 2 files load, the file stop and SIGTERM to the trainer
#      (supervise.sh then ends: "stop file, end"; stop_at.sh keeps its wait for the 80k save);
#   2. the data root at the resume: --data-root /workspace/gift (after --schedule linear, its place in the PR comment 7946330756) and
#      no look-ahead when logs/READY_cf-513av exists (DATA=auto) or DATA=local; else the Hub stream (TRAIN_LOOKAHEAD=4);
#   3. run.env and score.env of box_train/<run> on elisa: CODE, HEAD_CODE and SCORE_CODE of the new code, the FLAGS (the old files:
#      run.env.r1, score.env.r1); the 2 files to the box with the md5 of elisa; the code folder on the box with the md5 of elisa;
#   4. check_resume_av.py on the CPU of the box (check_resume, check_resume_mup, the strict load through resume_weights, the AdamW
#      state, the attention scale sqrt(32) / 64 of each layer with muP, the new stream position);
#   5. the logs of the first part on the box: supervise.log, first_rows.tsv, first_gpu.csv, first_cpu.tsv, train_sampler.log -> *_r1;
#      the file stop goes; supervise.sh (it resumes from the newest whole save: run.sh <save>, thus train.py --resume) and
#      oom_guard.sh; stop_at.sh must run;
#   6. train_sampler.sh with the new losses CSV <run>_r2_losses.csv; the trainer on the GPU with the allocator of run.env; the lines
#      "run.sh: ... --resume <save>" and "resumed <save> at step <k>000";
#   7. at 700 rows: first_steps.py, the event RESUME START (the rate, the data wait, the peak);
#   8. at the first save of the resume: first_save_check.py with the new code, the event RESUME SAVE CHECK.
# Each step and its time go to logs/switch_<run>.txt (the record). A failure prints ABORT, writes an event line and ends the script.
# switch_tok.sh (2026-12-23 00:3x UTC, the order of the orchestrator of about 00:33 UTC: "give cf-513bd and cf-513be the second HF token [...]
# If they run already, keep them, count their 429 retries, and if the count grows, switch at their first save (5k): stop right after the
# save, resume with the second token"): switch2_av.sh for a box of one GPU (cf-513bd, cf-513be), with the same code and the Hub stream: the
# only change of run.env is HF_TOKEN_FILE=/root/.cf513_hf_token2 (the second token, root only). Usage:
#   setsid -f nohup bash switch_tok.sh <run> <bd|be> "<short name>" <code sha8> >> logs/switch_<run>.log 2>&1 < /dev/null
# The text of switch2_av.sh (12:4x UTC, the order of the orchestrator of about 12:35 UTC: the Hub token gives 429; "Move all 3 trainers to the
# local copy at their next save, as soon as the copy is READY [...] Count for each run the chunks that a retry replaced while on the
# stream [...] Do not start a run from step 0: resume only"): switch_av.sh with 3 changes:
#   - WAIT_READY=1: step 2 waits for READY_cf-513av (up to 90 min) before the resume, so the resume reads the local copy;
#   - a stop that occurred before (a file stop, and supervise.sh ended with "stop file, end"): no new stop request (step 1 skips);
#   - step 1 records the Hub reads of the first part: the failed range reads (data.py reads the same bytes again, up to 20 tries)
#     and the replaced chunks (the line "a chunk failed, retry": after 20 failed reads of one range, the pool draws a new chunk).
#   [DATA=auto|local|hub] [WAIT_READY=1] setsid -f nohup bash switch2_av.sh <run> <GPU> <short name> <new code sha8> >> logs/switch_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN=${1:?}; X=${2:?}; SHORT=${3:?}; NEW=${4:?}; DATA=hub; G=0
case $X in bd) BXX=root@66.109.25.92; BPX=61153; LBX=cf-513bd;; be) BXX=root@204.244.133.155; BPX=33917; LBX=cf-513be;; *) echo "bd or be"; exit 2;; esac
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; R=$H/$RUN; D=$CF/box_train/$RUN
B=$BXX; BP=$BPX; LABEL=$LBX
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) switch_tok $SHORT: $*"; }
rec() { echo "$(date -u +%FT%TZ) $*" >> "$L/switch_$RUN.txt"; log "$*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { rec "ABORT: $*"; ev "SWITCH ABORT $SHORT on $LABEL: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
newest() { xa "ls $R/checkpoints/" | grep -E "^${RUN}(_r[0-9]+)?_[0-9]+k_optimizer\.pth$" | sed -E 's/.*_([0-9]+)k_optimizer\.pth$/\1/' | sort -n | tail -n 1; }
rec "start: the switch of $SHORT ($RUN, GPU $G) to the code $NEW at its next save, DATA=$DATA"
# 0. the GPU of the trainer takes no job of the dispatcher
# (a box of one GPU with no dispatcher: no HOLD file)
# 1. the stop at the next save
k0=$(newest); [ -n "$k0" ] || fail "no save on the box"
if xa "[ -e $R/stop ] && grep -q 'stop file, end' $R/logs/supervise.log"; then
  k0=0; rec "step 1: the trainer stopped before (a file stop, supervise.sh: $(xa "tail -n 1 $R/logs/supervise.log | cut -c1-100")): no new stop request"
elif xa "[ -e $R/stop ]"; then
  rec "step 1: a file stop exists and supervise.sh runs: the stop of switch_av.sh occurs now; wait for its end"; k0=0
else
  xa "cd $R && setsid -f nohup bash stop_next_save.sh 'the switch to the code $NEW and the local copy (the orders of the orchestrator of about 12:25 and 12:35 UTC)' >> logs/stop_next_save.log 2>&1 < /dev/null" || fail "no start of stop_next_save.sh"
  rec "step 1: stop_next_save.sh started on the box (the newest save before: ${k0}k; the trainer at $(xa "grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1 | cut -c1-60")). stop_next_save.sh of switch_av.sh (12:24 UTC) also waits: both stop at the same save"
fi
end=$(( $(date +%s) + 3 * 3600 ))
until xa "grep -q 'stop file, end' $R/logs/supervise.log"; do
  [ "$(date +%s)" -lt "$end" ] || fail "no end of supervise.sh after 3 h"
  xa "grep -q -E 'EMERGENCY save|starts used, end' $R/logs/supervise.log" && fail "supervise.sh ended for another cause: $(xa "tail -n 2 $R/logs/supervise.log" | paste -sd'|')"
  sleep 20
done
k=$(newest)
opt=$(xa "ls $R/checkpoints/" | grep -E "^${RUN}(_r[0-9]+)?_${k}k_optimizer\.pth$" | sort -V | tail -n 1); save=$R/checkpoints/${opt%_optimizer.pth}.pth
rec "step 1: the trainer stopped after its ${k}k save ($(xa "tail -n 4 $R/logs/stop_next_save.log | grep -E 'SIGTERM|SIGKILL' | tail -n 1 | cut -c1-200")); supervise.sh: $(xa "tail -n 1 $R/logs/supervise.log | cut -c1-120"); the last log line of the trainer: $(xa "grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1 | cut -c1-90")"
[ "$k" -gt "$k0" ] || fail "the newest save ${k}k is not newer than ${k0}k"
hub=$(xa "f=$R/logs/train.log; echo \"\$(grep -c -E 'range read .* failed' \$f) \$(grep -c 429 \$f) \$(grep -c 'a chunk failed, retry' \$f) \$(grep -c 'a source file failed, retry' \$f) \$(grep -o -E 'failed, try [0-9]+/20' \$f | sort -t' ' -k3 -V | tail -n 1 | cut -d' ' -f3)\"")
read -r n_fail n_429 n_chunk n_file max_try <<< "$hub"
rec "step 1: the Hub reads of the first part (to the ${k}k save): ${n_fail:-?} failed range reads (${n_429:-?} lines with 429; each read again with the same bytes, the most tries of one read ${max_try:-none} of 20), ${n_chunk:-?} replaced chunks ('a chunk failed, retry': a new chunk drawn), ${n_file:-?} small files read again (the same file)"
echo "${k} ${n_fail:-?} ${n_429:-?} ${n_chunk:-?} ${n_file:-?} ${max_try:-none}" > "$L/hub_reads_part1_$RUN.txt"
# 2. the data root (WAIT_READY=1: wait for the check of the local copy first)
if [ "${WAIT_READY:-0}" = 1 ] && [ ! -s "$L/READY_$LABEL" ]; then
  rec "step 2: wait for READY_$LABEL (the check of the local copy) before the resume"
  end=$(( $(date +%s) + 90 * 60 ))
  until [ -s "$L/READY_$LABEL" ]; do
    grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && fail "the check of the local copy failed"
    [ "$(date +%s)" -lt "$end" ] || fail "no READY_$LABEL after 90 min"
    sleep 15
  done
  rec "step 2: READY_$LABEL: $(cut -c1-20 "$L/READY_$LABEL")"
fi
if [ "$DATA" = local ] || { [ "$DATA" = auto ] && [ -s "$L/READY_$LABEL" ]; }; then LOCAL=1; else LOCAL=0; fi
rec "step 2: the data root at the resume: $([ $LOCAL = 1 ] && echo "the local copy (--data-root /workspace/gift; READY_$LABEL: $(cut -c1-20 "$L/READY_$LABEL" 2> /dev/null))" || echo "the Hub stream (no READY_$LABEL at the resume, or DATA=hub)")"
# 3. run.env and score.env
[ -e "$D/run.env.r1" ] || cp -p "$D/run.env" "$D/run.env.r1"; [ -e "$D/score.env.r1" ] || cp -p "$D/score.env" "$D/score.env.r1"
python3 - "$D" "$NEW" "$LOCAL" "$k" << 'PY' || fail "the edit of run.env or score.env"
import re, sys, time
d, new, local, k = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
s = open(f"{d}/run.env.r1").read()
s, n = re.subn(r"^HF_TOKEN_FILE=.*$", "HF_TOKEN_FILE=/root/.cf513_hf_token2", s, count=1, flags=re.M)
assert n == 1
s = re.sub(r"^CODE=/workspace/cf513/code_[0-9a-f]+$", f"CODE=/workspace/cf513/code_{new}", s, count=1, flags=re.M)
s = re.sub(r"^HEAD_CODE=/workspace/cf513/code_[0-9a-f]+$", f"HEAD_CODE=/workspace/cf513/code_{new}", s, count=1, flags=re.M)
m = re.search(r'^FLAGS="(.*)"$', s, flags=re.M)
flags = m.group(1)
if local:
    if "--data-root" not in flags:
        assert flags.count(" --schedule linear ") == 1
        flags = flags.replace(" --schedule linear ", " --schedule linear --data-root /workspace/gift ", 1)
    s = re.sub(r"^TRAIN_LOOKAHEAD=.*$", "TRAIN_LOOKAHEAD=", s, count=1, flags=re.M)
s = s[:m.start(1)] + flags + s[m.end(1):]
note = (f"# {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC (switch_tok.sh, the order of the orchestrator of about 00:33 UTC): the second Hub token (HF_TOKEN_FILE); the resume "
        f"from the {k}k save with the code {new}" + (", the local copy (--data-root /workspace/gift, no look-ahead)" if local else
        ", the Hub stream") + ". The old file: run.env.r1.\n")
open(f"{d}/run.env", "w").write(note + s)
t = open(f"{d}/score.env.r1").read()
t = re.sub(r"^SCORE_CODE=/workspace/cf513/code_[0-9a-f]+$", f"SCORE_CODE=/workspace/cf513/code_{new}", t, count=1, flags=re.M)
open(f"{d}/score.env", "w").write(t + f"# {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC (switch_av.sh): the scores of the stops after the switch use the code {new}.\n")
PY
rec "step 3: run.env and score.env of $D: $(diff <(grep -v '^#' "$D/run.env.r1") <(grep -v '^#' "$D/run.env") | grep '^[<>]' | cut -c1-140 | paste -sd'|'); score.env: $(grep '^SCORE_CODE' "$D/score.env")"
a=$(cd "$W/code_$NEW" && bash -c "$SUMS"); b=$(xa "cd $H/code_$NEW && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "code_$NEW md5 MISMATCH elisa $a box $b"
xa "cd $R && cp -p run.env run.env.r1 && cp -p score.env score.env.r1" || fail "no copy of the old files on the box"
scp -q -P "$BP" $O "$D/run.env" "$D/score.env" "$B:$R/" || fail "no copy of run.env and score.env"
a=$(cd "$D" && md5sum run.env score.env | md5sum | cut -c1-32); b=$(xa "cd $R && md5sum run.env score.env | md5sum | cut -c1-32")
[ "$a" = "$b" ] || fail "run.env and score.env: md5 MISMATCH elisa $a box $b"
rec "step 3: code_$NEW on the box: md5 of the tree $a... = elisa (the private snapshot); run.env and score.env on the box = elisa (md5 $b)"
# 4. check_resume_av.py
scp -q -P "$BP" $O "$W/check_resume_av.py" "$W/first_save_check.py" "$B:$R/" || fail "no copy of check_resume_av.py"
T=900 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 -W ignore check_resume_av.py \$CODE $save -- \$FLAGS" > "$L/check_resume_${RUN}_${k}k.txt" 2>&1
[ "$(tail -n 1 "$L/check_resume_${RUN}_${k}k.txt")" = PASS ] || fail "check_resume_av.py: $(tail -n 3 "$L/check_resume_${RUN}_${k}k.txt" | paste -sd'|' | cut -c1-400)"
rec "step 4: check_resume_av.py PASS: $(grep -E '^(save |check_resume|the model|the attention|no muP|the new stream)' "$L/check_resume_${RUN}_${k}k.txt" | cut -c1-240 | paste -sd';')"
ev "CHECK RESUME PASS $SHORT ${k}k (code $NEW) on $LABEL"
# 5. the logs of the first part, the new start
xa "cd $R/logs && for f in supervise.log first_rows.tsv first_gpu.csv first_cpu.tsv train_sampler.log oom_guard.log; do [ -e \$f ] && mv \$f \${f%.*}_r1.\${f##*.}; done; rm -f $R/stop; true" || fail "no move of the logs of the first part"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G is not free: $used (MiB used, processes)"
xa "cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null" || fail "no start of supervise.sh"
sleep 3
pids=$(xa "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \"\$p:\$(tr '\\0' ' ' < /proc/\$p/cmdline | cut -d' ' -f2)\"; done" | paste -sd' ')
grep -q "stop_at.sh" <<< "$pids" || { xa "cd $R && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"; rec "step 5: stop_at.sh did not run: started again"; }
rec "step 5: the logs of the first part moved to *_r1 on the box; the file stop removed; started: $pids"
# 6. the sampler, the GPU, the resume line
CSV=$R/checkpoints/${RUN}_r2_losses.csv
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $CSV $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && xa "grep -q 'resume' /proc/$pid/cmdline" && break; pid=""; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID with --resume"
sleep 60
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$D/run.env")
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF)=' | sort | paste -sd' '; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G${ALLOC:+ PYTORCH_CUDA_ALLOC_CONF=$ALLOC} 1" ] || fail "the trainer does not run on GPU $G with the allocator of run.env: $gpu"
for i in $(seq 1 40); do xa "grep -q '^resumed ' $R/logs/train.log" && break; xa "grep -q -i 'out of memory' $R/logs/train.log" && break; sleep 15; done
C=$L/resume_checks_$RUN.txt
xa "grep 'run.sh: python3' $R/logs/train.log | tail -n 1; grep ' parameters, ' $R/logs/train.log | tail -n 1; grep '^resumed ' $R/logs/train.log | tail -n 1; grep -m 1 'supervise: start' $R/logs/supervise.log" > "$C"
grep -q -E "^resumed .*_${k}k\.pth at step ${k}000$" "$C" || fail "no line 'resumed ... _${k}k.pth at step ${k}000': $(paste -sd'|' "$C" | cut -c1-300)"
grep -q -F -- "--resume $save" "$C" || fail "run.sh has no --resume of the ${k}k save"
grep -q -F -- "$H/code_$NEW/train.py" "$C" || fail "run.sh does not run the code $NEW"
rec "step 6: the trainer PID $pid on GPU $G ($gpu); $(grep '^resumed ' "$C"); run.sh: $(grep -o -E 'python3 [^ ]*train.py' "$C"), $([ $LOCAL = 1 ] && echo 'with --data-root /workspace/gift' || echo 'the Hub stream')"
# 7. the first steps of the resume
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  if ! xa "kill -0 $pid"; then
    xa "grep -q -i 'out of memory' $R/logs/train.log" && { ev "TRAINER OOM $SHORT (resume) on $LABEL GPU $G: $(xa "grep -i -m 1 'out of memory' $R/logs/train.log" | cut -c1-240)"; exit 2; }
    fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-400)"
  fi
  sleep 30
done
S=$L/first_steps_${RUN}_resume; mkdir -p "$S"
scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$B:$CSV" "$S/" || fail "no copy of the samples"
python3 "$W/first_steps.py" "$S/first_rows.tsv" "$S/first_gpu.csv" "$S/first_cpu.tsv" "$S/train.log" > "$S/first_steps.txt" 2>&1
use=$(grep -o -E "^GPU use from step [0-9]+ to step [0-9]+: mean [0-9.]+" "$S/first_steps.txt" | awk '{print $NF}')
[ -n "$use" ] && echo "data wait from the GPU use: about $(python3 -c "print(f'{100 - $use:.0f}')") % of the step time (100 % minus the mean GPU use $use %)" >> "$S/first_steps.txt"
ema=$(python3 -c "
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
print(f\"ema_tau at step {r[0]['step']}: {float(r[0]['ema_tau']):.10f}, at step {r[-1]['step']}: {float(r[-1]['ema_tau']):.10f}; loss at step {r[-1]['step']}: {float(r[-1]['loss']):.4f}\")" "$S/${RUN}_r2_losses.csv" 2>&1)
rec "step 7: the first steps of the resume: $(grep -E '^(rate near|rate from|GPU use|peak|data wait)' "$S/first_steps.txt" | paste -sd';'); $ema"
ev "RESUME START $SHORT from ${k}k (code $NEW, $([ $LOCAL = 1 ] && echo 'the local copy' || echo 'the Hub stream')) on $LABEL GPU $G: $(grep -E '^(rate near|rate from|GPU use|peak|data wait)' "$S/first_steps.txt" | paste -sd';'); $ema"
# 8. the first save of the resume
for i in $(seq 1 480); do n=$(xa "ls $R/checkpoints/" | grep -E "^${RUN}_r[0-9]+_[0-9]+k_optimizer\.pth$" | tail -n 1); [ -n "$n" ] && break; sleep 15; done
[ -n "$n" ] || fail "no save of the resume after 2 h"
sleep 20
s=${n%_optimizer.pth}
T=600 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 first_save_check.py \$CODE checkpoints/$s.pth checkpoints/${s}_optimizer.pth -- \$FLAGS" > "$L/first_save_check_${RUN}_resume.txt" 2>&1
if [ "$(tail -n 1 "$L/first_save_check_${RUN}_resume.txt")" = PASS ]; then
  rec "step 8: first_save_check.py of $s: PASS"
  ev "RESUME SAVE CHECK PASS $SHORT ($s): $(grep -E '^(save of|forecast_query)' "$L/first_save_check_${RUN}_resume.txt" | paste -sd';')"
else
  rec "step 8: first_save_check.py of $s: FAIL"
  ev "RESUME SAVE CHECK FAIL $SHORT ($s): $(paste -sd';' "$L/first_save_check_${RUN}_resume.txt" | cut -c1-400)"
fi
rec "end"
