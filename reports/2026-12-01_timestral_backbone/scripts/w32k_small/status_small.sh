#!/bin/bash
# cf#513, 2026-12-21: status.sh of w32k_c_rep1c for a small run (TAG S64 or S128): the newest log line of the trainer, its PID
# and state, GPU 0, the newest save, the S3 record lines, the free disk of /home, the last lines of supervise, stop_at, the
# S3 loop and the jobs, the alerts of train.log, the loss bins (loss_trend.py of w32k_c_rep1c), the data wait of the last
# 1,000 steps (data_wait.tsv).
#   bash status_small.sh <TAG>
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
pid=$(cat "$D/trainer.pid" 2> /dev/null)
echo "$(date -u +%FT%TZ) status ($TAG): trainer $pid $(kill -0 "$pid" 2> /dev/null && echo alive || echo DEAD); $(grep -E '^\[' "$D/logs/train.log" 2> /dev/null | tail -n 1)"
echo "  GPU 0: $(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader); newest save: $(ls -t "$D"/checkpoints/*_optimizer.pth 2> /dev/null | head -n 1 | xargs -r basename); S3 record lines: $(cat "$D/s3_record.tsv" 2> /dev/null | wc -l); /home free: $(df -h /home | awk 'NR==2{print $4}')"
echo "  supervise: $(tail -n 1 "$D/logs/supervise.log" 2> /dev/null | cut -c1-120)"
echo "  stop_at: $(tail -n 1 "$D/logs/stop_at.log" 2> /dev/null | cut -c1-120)"
echo "  s3_loop: $(tail -n 1 "$W/logs/s3_loop_$TAG.log" 2> /dev/null | cut -c1-160)"
echo "  jobs: $(tail -n 1 "$D/logs/elisa_jobs.log" 2> /dev/null | cut -c1-160)"
grep -h -E "Traceback|Error|EMERGENCY|nan|NaN| inf|a chunk failed" "$D/logs/train.log" 2> /dev/null | tail -n 3 | sed 's/^/  ALERT: /' | cut -c1-200
python3 "$CF/w32k_c_rep1c/loss_trend.py" "$D/checkpoints/${RUN}_losses.csv" 1000 2> /dev/null | sed "s/^/  /"
tail -n 10 "$D/logs/data_wait.tsv" 2> /dev/null | awk '{w+=$3; t+=$4; n=$2} END {if (t > 0) printf "  data wait of the last 1,000 steps (to step %d): %.1f %%\n", n, 100 * w / t}'
