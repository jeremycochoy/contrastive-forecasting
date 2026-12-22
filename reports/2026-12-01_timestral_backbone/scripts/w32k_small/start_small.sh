#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): the start of the trainer of a small run (TAG S64 or S128) on elisa GPU 0,
# as the start of [C] + L_rep: in the run folder supervise.sh (run.sh: the trainer through train_lookahead.py) and stop_at.sh
# (80k); in w32k_small oom_guard_small.sh, net_sampler_small.sh, s3_loop_small.sh, first_save_after_small.sh, and
# train_sampler.sh of w32k_c_rep1c (nvidia-smi each second, the rows and the CPU use, to 1,200 rows). Each job: setsid.
# With JOBS=1, elisa_jobs.sh (elisa_jobs_small.sh) starts too and waits for the end of the trainer and the file heads.go.
# It refuses to start when GPU 0 has another process.
#   bash start_small.sh <TAG>
set -uo pipefail
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
[ -e "$D/run.env" ] || { echo "no run folder $D"; exit 2; }
[ -e "$D/trainer.pid" ] && kill -0 "$(cat "$D/trainer.pid")" 2> /dev/null && { echo "a trainer of $TAG runs"; exit 2; }
used=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$used" -eq 0 ] || { echo "GPU 0 has $used process(es): no start"; nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv; exit 2; }
cd "$D" || exit 2
setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null
setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null
# No head job on elisa (the order of the orchestrator, 2026-12-21 about 14:10 UTC: the head box cf-513at does the heads
# and the scores of the sphere runs). JOBS=1 starts elisa_jobs.sh (it waits for the end of the trainer and for heads.go).
if [ "${JOBS:-0}" = 1 ]; then
  cp -p "$W/elisa_jobs_small.sh" "$D/elisa_jobs.sh"
  setsid -f nohup bash elisa_jobs.sh >> logs/elisa_jobs.log 2>&1 < /dev/null
fi
cd "$W" || exit 2
setsid -f nohup bash oom_guard_small.sh "$TAG" >> "logs/oom_guard_$TAG.log" 2>&1 < /dev/null
setsid -f nohup bash "$CF/w32k_c_rep1c/train_sampler.sh" "$D" "$D/checkpoints/${RUN}_losses.csv" 0 1200 7200 \
  >> "$D/logs/train_sampler.log" 2>&1 < /dev/null
setsid -f nohup bash net_sampler_small.sh "$TAG" 400000 > /dev/null 2>&1 < /dev/null
setsid -f nohup bash s3_loop_small.sh "$TAG" >> "logs/s3_loop_$TAG.log" 2>&1 < /dev/null
setsid -f nohup bash first_save_after_small.sh "$TAG" >> "logs/first_save_after_$TAG.log" 2>&1 < /dev/null
sleep 5
echo "$(date -u +%FT%TZ) start_small ($TAG): $(pgrep -f "bash supervise.sh" -a | while read -r p _; do [ "$(readlink /proc/$p/cwd)" = "$D" ] && echo "supervise $p"; done) $(pgrep -f "bash stop_at.sh" -a | while read -r p _; do [ "$(readlink /proc/$p/cwd)" = "$D" ] && echo "stop_at $p"; done); trainer.pid: $(cat "$D/trainer.pid" 2> /dev/null)"
