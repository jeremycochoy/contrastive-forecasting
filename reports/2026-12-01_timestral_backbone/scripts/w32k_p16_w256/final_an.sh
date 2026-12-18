#!/bin/bash
# cf#513, 2026-12-17: the final check of cf-513an after the failure of its GPU 1 (about 20:32 UTC; the box hangs on some reads of
# /proc). box_final_check.sh in parts, each command with a timeout, no process listing: (1) eval_to_s3.py of each stop that ran on
# cf-513an (from elisa); (2) s3_heads_check.py of these heads; (3) the S3 record of each save of runs A, B and C (the puller
# checked each ETag at the copy); (4) the small files of /workspace/cf513 and /workspace/stage2_check and copy_gift.log to
# box_archive/cf-513an_2026-12-17/ on elisa (rsync with a timeout); (5) our token file deleted.
#   bash final_an.sh > logs/cf-513an_final_check.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; PY=/home/jupyter/rnd/.venv/bin/python3; SB=$CF/scratch_b256; B=root@154.7.90.1; P=46047; H=/workspace/cf513
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
RA=timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k; RB=timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k
RC=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
log() { echo "$(date -u +%FT%TZ) final cf-513an: $*"; }
for item in "$RA:20 40" "$RB:40 80" "$RC:10"; do
  run=${item%%:*}; stops=${item#*:}
  log "== $run: the heads of cf-513an: $stops"
  timeout 900 "$PY" "$SB/s3_heads_check.py" "$run" "$B" "$P" "$stops" 2>&1 | tail -n 2
  for k in $stops; do timeout 900 "$PY" "$SB/eval_to_s3.py" "$run" "$k" 2>&1 | tail -n 1; done
done
for run in $RA $RB $RC; do
  case $run in $RC) last=50;; *) last=80;; esac
  miss=""; for k in $(seq 0 5 $last) 1; do [ "$k" = 0 ] && k=0; grep -q -E "/ckpt/${run}(_r[0-9]+)?_${k}k\.pth$" "$CF/$run/s3_box_record.tsv" || miss="$miss ${k}k"; done
  opt=$(grep -o -E "_[0-9]+k_optimizer\.pth$" "$CF/$run/s3_box_record.tsv" | sed -E 's/_([0-9]+k)_optimizer.pth/\1/' | paste -sd' ')
  fin=$(grep -c -E "_final(_optimizer)?\.pth$" "$CF/$run/s3_box_record.tsv")
  log "$run: S3 record: backbones 0k to ${last}k each 5k and 1k: missing:${miss:- none}; optimizer files copied: $opt; _final files: $fin"
done
A=$CF/box_archive/cf-513an_2026-12-17; mkdir -p "$A"
timeout 300 rsync -a -e "ssh -p $P $O" "$B:/workspace/logs/copy_gift.log" "$A/" < /dev/null && log "pull of copy_gift.log" || log "pull of copy_gift.log FAILED (rc $?)"
for d in cf513 stage2_check; do
  timeout 1200 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='*.part' --exclude='__pycache__' --exclude='code_*/' \
    --exclude='gift_pretrain_index.json.gz' -e "ssh -p $P $O" "$B:/workspace/$d/" "$A/$d/" < /dev/null \
    && log "pull of /workspace/$d: $(find "$A/$d" -type f | wc -l) files" || log "pull of /workspace/$d FAILED or cut (rc $?): $(find "$A/$d" -type f 2> /dev/null | wc -l) files"
done
timeout 60 ssh -n $O -p "$P" "$B" "rm -f /root/.cf513_hf_token /root/.cf513_hf_token2; ls /root/.cf513_hf_token* 2> /dev/null | wc -l" | sed "s/^/$(date -u +%FT%TZ) final cf-513an: our token files deleted, left: /" || log "token delete: no answer"
log "end"
