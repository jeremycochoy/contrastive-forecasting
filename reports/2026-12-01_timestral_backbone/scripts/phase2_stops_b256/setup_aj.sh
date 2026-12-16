#!/bin/bash
# cf#513, 2026-12-16: the setup of cf-513aj (2x RTX PRO 6000 WS) for Task B and the heads, while the copy of
# GiftEvalPretrain runs. In order:
#   1. code_3c5e53e4 to the box (copy_code_s3.py through S3, else copy_code_tar.sh: md5 of the tree, MATCH);
#   2. setup_new_box.sh of Task B: gcc, the GIFT-Eval seed, setup_box.sh (the base, the code folder and the run folder,
#      each with an md5 check, setup_done_<B>);
#   3. the check folder /workspace/stage2_check (data.py and the index of code_3c5e53e4, check_local_copy.py,
#      head_batch_md5.py).
#   setsid -f nohup bash setup_aj.sh >> logs/setup_aj.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts
BOX=root@154.7.90.1; PORT=41198; LABEL=cf-513aj; B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_aj: $*"; }
log "start"
x "mkdir -p /workspace/cf513"
# 09:44 UTC: the ssh link from elisa to cf-513aj gave about 70 KB/s, so the code went through S3 (copy_code_s3.py, by hand).
grep -q " MATCH" "$L/code_3c5e53e4_$LABEL.log" || BOX=$BOX PORT=$PORT SHA8=3c5e53e4 bash "$CF/runner/copy_code_tar.sh" >> "$L/code_3c5e53e4_$LABEL.log" 2>&1
grep -q " MATCH" "$L/code_3c5e53e4_$LABEL.log" || { log "FAIL: the copy of code_3c5e53e4: $(tail -n 1 "$L/code_3c5e53e4_$LABEL.log")"; exit 2; }
log "code_3c5e53e4: $(tail -n 1 "$L/code_3c5e53e4_$LABEL.log")"
BOX=$BOX PORT=$PORT LABEL=$LABEL CODE=code_3c5e53e4 RUN=$B LOGS=$L timeout 3600 bash "$CF/runner/setup_new_box.sh" > "$L/setup_new_box_$LABEL.log" 2>&1
grep -q "setup_done_$B written" "$L/setup_new_box_$LABEL.log" || { log "FAIL: the setup of $B: $(tail -n 2 "$L/setup_new_box_$LABEL.log" | paste -sd'|')"; exit 2; }
log "setup_box.sh done: $(tail -n 1 "$L/setup_new_box_$LABEL.log")"
x "mkdir -p /workspace/stage2_check/code" && scp -q $O -P "$PORT" "$CF/code_3c5e53e4/data.py" "$CF/code_3c5e53e4/gift_pretrain_index.json.gz" "$BOX:/workspace/stage2_check/code/" \
  && scp -q $O -P "$PORT" "$S/box/check_local_copy.py" "$S/box/head_batch_md5.py" "$BOX:/workspace/stage2_check/" || { log "FAIL: no check folder"; exit 2; }
log "end: the check folder /workspace/stage2_check"
