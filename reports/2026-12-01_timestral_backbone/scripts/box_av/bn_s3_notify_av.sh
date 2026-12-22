#!/bin/bash
# cf#513, 2026-12-22 (the head plan of the orchestrator of about 14:10 UTC, with its correction): the [BN] heads of 20k, 40k and 80k go to
# the shared ablation queue (the ablation runners claim them). "You only send me one line when each [BN] save (20k, 40k, 80k) is in S3."
# Each 60 s it reads the S3 record of the elisa puller of [BN] ($CF/<[BN]>/s3_box_record.tsv): when the backbone and the optimizer file
# of a stop are in S3, one event line BN SAVE IN S3 <k>k (the runner sends the line). It ends after the 80k pair.
#   setsid -f nohup bash bn_s3_notify_av.sh >> logs/bn_s3_notify_av.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs
BN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; REC=$CF/$BN/s3_box_record.tsv
for k in 20 40 80; do
  until grep -q -E "/ckpt/${BN}(_r[0-9]+)?_${k}k\.pth$" "$REC" 2> /dev/null && grep -q -E "/ckpt/${BN}(_r[0-9]+)?_${k}k_optimizer\.pth$" "$REC" 2> /dev/null; do sleep 60; done
  keys=$(grep -o -E "manual/cf_runs/cf-513/${BN}/ckpt/${BN}(_r[0-9]+)?_${k}k(_optimizer)?\.pth$" "$REC" | sort -u | sed 's#.*/##' | paste -sd' ')
  echo "$(date -u +%FT%TZ) BN SAVE IN S3 ${k}k: s3://model.artifacts/manual/cf_runs/cf-513/$BN/ckpt/: $keys" >> "$L/events.log"
  echo "$(date -u +%FT%TZ) bn_s3_notify: ${k}k: $keys"
done
echo "$(date -u +%FT%TZ) bn_s3_notify: end (the 80k pair is in S3)"
