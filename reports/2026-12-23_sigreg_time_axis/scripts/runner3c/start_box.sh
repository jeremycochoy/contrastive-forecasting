#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md): the start of run 3c on cf-528d, from elisa (start_box.sh of run 3b, scripts/runner3b/). The
# copy of run 3b stays on the box: step 1 finds the 3 end lines at once, then checks the copy again (--sha256). GPU 1 still runs
# the last jobs of run 3b (the heads and the scores of 10k, 20k and 40k): step 4 needs GPU 0 free only, and step 5 gives GPU 1
# to the queue of run 3c only after handoff_gpu1.sh ends. Each step must pass; a failure prints ABORT and ends.
#   1. The local copy: the line "end: rc 0" of /workspace/logs/copy_gift.log and of its 2 parts (copy_gift_part_a.log,
#      copy_gift_part_b.log: run 2), then check_local_copy.py --sha256 of cf#513
#      (reports/2026-12-01_timestral_backbone/scripts/box/check_local_copy.py) with no token, against the index of the code:
#      PASS (logs/check_local_copy.log).
#   2. The code: the md5 of the tree /workspace/code_c9239c99 = 2783dac8d2a4f4e15575671c0292d131 (the elisa copy).
#   3. The run folder box_run/<run> to /workspace/cf528/<run>: the md5 of the tree on both sides.
#   4. GPU 0 is free (less than 1,000 MiB used, no process). GPU 1: its use (a job of run 3b, or free).
#   5. supervise.sh, stop_at.sh and oom_guard.sh of [S64] in the run folder (the trainer on GPU 0); logs/gpu0.job;
#      handoff_gpu1.sh (/workspace/runner3c/) and logs/gpu1.job = "hold - - <its PID>"; jobs_box.sh; the elisa puller pull.sh.
#   6. The trainer runs on GPU 0 with the environment of run.env (CUDA_VISIBLE_DEVICES=0, HF_HUB_OFFLINE=1, the allocator, 4
#      threads), and its first lines (the command, the model line, the first batch) equal those of [S64] but for the run name.
#   bash start_box.sh >> logs/start_box.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@91.226.144.238; P=40322; H=/workspace/cf528/$RUN; WT=/tmp/contrastive-forecasting-528
CODE=/workspace/code_c9239c99; CODE_MD5=2783dac8d2a4f4e15575671c0292d131
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_box: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
L=$W/logs; mkdir -p "$L"
# 1. the local copy
log "1. wait for the end of the copy (copy_gift.log)"
end=$(( $(date +%s) + 4 * 3600 ))
CL="/workspace/logs/copy_gift.log /workspace/logs/copy_gift_part_a.log /workspace/logs/copy_gift_part_b.log"   # the main copy and its 2 parts
until xb "for f in $CL; do grep -q -E 'copy( part_[ab])?: end: rc 0' \$f || exit 1; done"; do
  xb "grep -q -E 'copy( part_[ab])?: end: rc [1-9]' $CL" && fail "the copy ended with an error: $(xb "grep -h -E ': end: rc' $CL" | paste -sd'|')"
  [ "$(date +%s)" -lt "$end" ] || fail "no end of the copy after 4 h"
  sleep 60
done
log "the copy: $(xb "grep -h -E ': end: rc 0' $CL" | paste -sd'|')"
if ! grep -q -x 'local copy: PASS' "$L/check_local_copy.log" 2> /dev/null; then
  scp -q -P "$P" $O "$WT/reports/2026-12-01_timestral_backbone/scripts/box/check_local_copy.py" "$B:/workspace/check_local_copy.py" || fail "no copy of check_local_copy.py"
  xb "cd /workspace && rm -f logs/check_local_copy.log && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/workspace/hf_home_check OMP_NUM_THREADS=1 setsid -f nohup bash -c 'python3 check_local_copy.py /workspace/gift $CODE/gift_pretrain_index.json.gz --sha256 --workers 12; echo rc \$?' > logs/check_local_copy.log 2>&1 < /dev/null" || fail "no start of check_local_copy.py"
  log "1. check_local_copy.py --sha256 (12 workers, no token) runs on the box"
  end=$(( $(date +%s) + 2 * 3600 ))
  until xb "grep -q -E '^rc [0-9]+$' /workspace/logs/check_local_copy.log"; do
    [ "$(date +%s)" -lt "$end" ] || fail "check_local_copy.py: no end after 2 h"; sleep 30
  done
  scp -q -P "$P" $O "$B:/workspace/logs/check_local_copy.log" "$L/check_local_copy.log"
  sed "s/^/$(date -u +%FT%TZ) check_local_copy: /" "$L/check_local_copy.log"
  grep -q -x 'local copy: PASS' "$L/check_local_copy.log" || fail "check_local_copy.py: no PASS ($(tail -n 2 "$L/check_local_copy.log" | paste -sd'|'))"
fi
ev "COPY CHECK PASS: $(grep -E '^(1|2|3)\. ' "$L/check_local_copy.log" | cut -c1-120 | paste -sd';')"
# 2. the code
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "2. $CODE md5 $b = the elisa copy"
# 3. the run folder
xb "[ ! -e $H ]" || fail "$H exists on the box"
xb "mkdir -p /workspace/cf528" && timeout 600 rsync -a -e "ssh -p $P $O" "$W/../box_run/$RUN/" "$B:$H/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$W/../box_run/$RUN" && bash -c "$SUMS"); b=$(xb "cd $H && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H md5 elisa $a, box $b"
log "3. $H md5 $a on both sides"
# 4. the GPUs: GPU 0 free; GPU 1 may run a job of run 3b
u=$(xb "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU 0 is not free: $u (MiB used, processes)"
H3B=/workspace/cf528/$R3B
log "4. GPU 0 is free; GPU 1: $(xb "nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits") MiB, the run-3b job '$(xb "cat $H3B/logs/gpu1.job 2> /dev/null || echo none")'"
# 5. the trainer, the queue and the puller
hold3b=$(xb "awk '\$1 == \"hold\" {print \$NF}' $H3B/logs/gpu0.job 2> /dev/null")
[ -n "$hold3b" ] && xb "kill -0 $hold3b" || fail "no GPU-0 hold of run 3b ($H3B/logs/gpu0.job)"
scp -q -P "$P" $O "$W/handoff_gpu1.sh" "$B:/workspace/runner3c/handoff_gpu1.sh" || fail "no copy of handoff_gpu1.sh"
xb "cd /workspace/runner3c && setsid -f bash -c 'echo \$\$ > /workspace/runner3c/handoff_gpu1.pid; exec bash handoff_gpu1.sh $H3B $hold3b' >> /workspace/runner3c/handoff_gpu1.log 2>&1 < /dev/null"
sleep 2; hp=$(xb "cat /workspace/runner3c/handoff_gpu1.pid"); [ -n "$hp" ] && xb "kill -0 $hp" || fail "no handoff_gpu1.sh on the box"
xb "mkdir -p $H/logs && echo 'hold - - $hp' > $H/logs/gpu1.job"
log "5. (before the trainer) handoff_gpu1.sh $hp (the run-3b GPU-0 hold $hold3b); logs/gpu1.job = 'hold - - $hp'"
xb "mkdir -p $H/logs && cd $H && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null"
sleep 3
sp=$(xb "for p in \$(pgrep -f '^bash supervise[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $H ] && echo \$p; done" | head -n 1)
[ -n "$sp" ] || fail "no supervise.sh on the box"
xb "echo 'trainer - - $sp' > $H/logs/gpu0.job && cd $H && setsid -f nohup bash jobs_box.sh >> logs/jobs_box.log 2>&1 < /dev/null"
pids=$(xb "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard|jobs_box)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $H ] && echo \"\$(tr '\\0' ' ' < /proc/\$p/cmdline | cut -d' ' -f2):\$p\"; done" | paste -sd' ')
log "5. on the box: $pids"
(cd "$W" && setsid -f nohup bash pull.sh >> "$L/pull.log" 2>&1 < /dev/null)
log "5. the elisa puller pull.sh (logs/pull.log)"
# 6. the trainer
pid=""; for i in $(seq 1 40); do pid=$(xb "cat $H/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xb "kill -0 $pid" && break; pid=""; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID"
for i in $(seq 1 40); do xb "grep -q '^first batch' $H/logs/train.log" && break; xb "kill -0 $pid" || break; sleep 15; done
envl=$(xb "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' | sed -E 's/^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.*/\1=(set)/' | LC_ALL=C sort | paste -sd' '; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'; nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits")
log "6. the trainer PID $pid: $(paste -sd' ' <<< "$envl") (then: 1 when nvidia-smi of GPU 0 lists the PID; the MiB used on GPU 0)"
want="CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
[ "$(head -n 1 <<< "$envl")" = "$want" ] || fail "the environment of the trainer: '$(head -n 1 <<< "$envl")', not '$want'"
listed=$(sed -n 2p <<< "$envl"); mib=$(sed -n 3p <<< "$envl")
[ "$listed" = 1 ] || [ "${mib:-0}" -ge 1000 ] 2> /dev/null || fail "the trainer does not use GPU 0 (listed $listed, $mib MiB)"
C=$L/start_checks.txt
xb "grep -m 1 'run.sh: python3' $H/logs/train.log; grep -m 1 ' parameters, ' $H/logs/train.log; grep -m 1 '^first batch' $H/logs/train.log" > "$C"
s64=$(git -C "$WT" show "origin/experiments:reports/2026-12-01_timestral_backbone/results/$S64/logs/train.log" | head -n 6)
for pat in ' parameters, ' '^first batch'; do
  a=$(grep -m 1 -E -- "$pat" "$C" | sed "s/$RUN/<run>/"); b=$(grep -m 1 -E -- "$pat" <<< "$s64" | sed "s/$S64/<run>/")
  if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "= [S64]: $a" >> "$C"; else echo "NOT [S64]: new '$a', [S64] '$b'" >> "$C"; fi
done
log "6. the first lines: $(paste -sd'|' "$C" | cut -c1-900)"
grep -q '^NOT \[S64\]' "$C" && ev "START NOTE: a first line differs from [S64] (logs/start_checks.txt)"
ev "TRAINER START (run 3c) on cf-528d GPU 0: PID $pid, supervise.sh $sp; $(grep -m 1 ' parameters, ' "$C" | cut -d: -f2- | cut -c1-120); $(grep -m 1 '^first batch' "$C")"
echo "$pid $sp"
