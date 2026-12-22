#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md, the plan of the orchestrator of about 18:4x UTC: "Do the final checks (all saves
# in S3, the records), release Tonk"): the steps of box_final_check.sh of w32k_p16 for cf-513aw, with the stops of this
# box. In order:
#   1. no GPU job of ours on the box; the score loops and head followers of the box stop;
#   2. no head on this box: the orchestrator (about 18:55 UTC) stopped the [SC64] 10k head (0.82 steps/s on the Hub); the 10 heads go
#      to the 5090 ablation boxes;
#   3. for both runs: s3_complete_check.py with the stops 10 20 40 60 80 (each backbone save, the optimizer files of the 5 stops,
#      the 2 _final files, each head final of the box, in S3 with the bytes of the box);
#   4. all files that are not .pth or .pt to $CF/box_archive/cf-513aw_2026-12-22/ on elisa;
#   5. our Hub token file of the box goes.
#   bash final_check_aw.sh > logs/cf-513aw_final_check.log 2>&1
set -uo pipefail
LABEL=cf-513aw; BOX=root@192.165.134.28; PORT=25717
R0=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; PY=/home/jupyter/rnd/.venv/bin/python3; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) final $LABEL: $*"; }
jobs=$(timeout 60 ssh -n $O -p "$PORT" "$BOX" "pgrep -c -f 'python3 .*/([t]rain_head|[s]core|[t]rain)[.]py .*/workspace/cf513/' || true")
[ "$jobs" = 0 ] || { log "ABORT: $jobs of our GPU jobs run on the box"; exit 2; }
timeout 60 ssh -n $O -p "$PORT" "$BOX" "for d in /workspace/cf513/timestral_*; do touch \$d/score_stop; done; for p in \$(pgrep -f '^bash [s]core_loop'); do case \$(readlink /proc/\$p/cwd) in /workspace/cf513/*) kill \$p;; esac; done; n=0; for p in \$(pgrep -f '^bash ([s]core_loop|[f]ollow_heads)'); do case \$(readlink /proc/\$p/cwd) in /workspace/cf513/*) n=\$((n + 1));; esac; done; echo \"our score loops and head followers left: \$n\"" | sed "s/^/$(date -u +%FT%TZ) final $LABEL: /"
for run in $R0 $R1; do
  log "== $run: the saves of the stops 10 20 40 60 80"
  timeout 1800 "$PY" "$S/s3_complete_check.py" "$run" "$BOX" "$PORT" --stops "10 20 40 60 80" --keep-optimizer "10 20 40 60 80" 2>&1 | grep -E "NOT|COMPLETE" | cut -c1-200
done
A=$CF/box_archive/${LABEL}_2026-12-22; mkdir -p "$A"
timeout 900 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='*.part' --exclude='__pycache__' --exclude='code_*/' \
  --exclude='gift_pretrain_index.json.gz' -e "ssh -p $PORT $O" "$BOX:/workspace/cf513/" "$A/cf513/" < /dev/null && log "pull of /workspace/cf513: $(find "$A/cf513" -type f | wc -l) files"
timeout 300 rsync -a -e "ssh -p $PORT $O" "$BOX:/workspace/logs/" "$A/logs/" < /dev/null && log "pull of /workspace/logs: $(find "$A/logs" -type f | wc -l) files"
timeout 60 ssh -n $O -p "$PORT" "$BOX" "rm -f /root/.cf513_hf_token /root/.cf513_hf_token2; ls /root/.cf513_hf_token* 2> /dev/null | wc -l" \
  | sed "s/^/$(date -u +%FT%TZ) final $LABEL: our token files deleted, left: /"
log "end"
