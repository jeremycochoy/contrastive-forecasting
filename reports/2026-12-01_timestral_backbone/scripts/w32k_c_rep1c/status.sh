#!/bin/bash
# cf#513, 2026-12-20: one status line of the elisa run: the newest log line of the trainer, the trainer PID and its state, the
# GPU 0 memory and use, the newest save, the S3 objects of the run, the free disk of /home, the last lines of supervise,
# stop_at, s3_loop and elisa_jobs.
#   bash status.sh
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
RUN=$(basename "$D"); W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
pid=$(cat "$D/trainer.pid" 2> /dev/null)
echo "$(date -u +%FT%TZ) status: trainer $pid $(kill -0 "$pid" 2> /dev/null && echo alive || echo DEAD); $(grep -E '^\[' "$D/logs/train.log" | tail -n 1)"
echo "  GPU 0: $(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader); newest save: $(ls -t "$D"/checkpoints/*_optimizer.pth 2> /dev/null | head -n 1 | xargs -r basename); S3 record lines: $(cat "$D/s3_record.tsv" 2> /dev/null | wc -l); /home free: $(df -h /home | awk 'NR==2{print $4}')"
echo "  supervise: $(tail -n 1 "$D/logs/supervise.log" | cut -c1-120)"
echo "  stop_at: $(tail -n 1 "$D/logs/stop_at.log" | cut -c1-120)"
echo "  s3_loop: $(tail -n 1 "$W/logs/s3_loop.log" | cut -c1-160)"
echo "  elisa_jobs: $(tail -n 1 "$D/logs/elisa_jobs.log" | cut -c1-160)"
grep -h -E "Traceback|Error|EMERGENCY|nan|NaN| inf" "$D/logs/train.log" 2> /dev/null | tail -n 3 | sed 's/^/  ALERT: /' | cut -c1-200
python3 "$W/loss_trend.py" "$D/checkpoints/${RUN}_losses.csv" 1000 2> /dev/null | sed "s/^/  /"
