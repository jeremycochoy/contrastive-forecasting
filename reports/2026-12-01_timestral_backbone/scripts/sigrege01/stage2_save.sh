#!/bin/bash
# At a save K of the second stage (timestral_w8192_align_rep1c_cov_d2z80k on cf-513u): the pair goes to S3 at once (the
# arguments of the puller of the run), then head_box_start.sh K on the head box cf-513t (the pair from S3, md5 = ETag, the
# head with --covariates and the 2 scores), then its elisa puller pull_head_box.sh K.
#   HBOX=root@<ip> HPORT=<port> bash stage2_save.sh <K>
set -uo pipefail
K="${1:?}"; HBOX="${HBOX:?}"; HPORT="${HPORT:?}"
RUN=timestral_w8192_align_rep1c_cov_d2z80k; CF=/home/jupyter/cf_runs/cf-513
log() { echo "$(date -u +%FT%TZ) stage2 ${K}k: $*"; }
P=$(for p in $(pgrep -f 'pull_box[.]sh'); do [ "$(tr '\0' '\n' < /proc/$p/environ | grep '^RUN=')" = "RUN=$RUN" ] && echo $p; done | head -1)
[ -n "$P" ] || { log "ABORT: no puller of $RUN"; exit 2; }
env_of() { tr '\0' '\n' < /proc/$P/environ | sed -n "s/^$1=//p"; }
timeout 1200 /home/jupyter/rnd/.venv/bin/python3 "$CF/tools_sigrege01/s3_box_copy.py" copy "$RUN" "$(env_of BOX)" "$(env_of BOX_PORT)" \
  --stops "$(env_of STOPS)" --box-h /workspace/cf513 --record "$CF/$RUN/s3_box_record.tsv" $(env_of S3_ARGS) 2>&1 | tail -n 4
grep -q -E "/${RUN}_${K}k_optimizer\.pth$" "$CF/$RUN/s3_box_record.tsv" || { log "ABORT: the ${K}k pair is not in S3 yet"; exit 2; }
BOX=$HBOX PORT=$HPORT RUN=$RUN LABEL=cf-513t bash "$CF/runner/head_box_start.sh" "$K" || { log "ABORT: head_box_start.sh"; exit 2; }
BOX=$HBOX PORT=$HPORT RUN=$RUN LABEL=cf-513t SHA=fa01ce5e setsid -f nohup bash "$CF/runner/pull_head_box.sh" "$K" \
  >> "$CF/stage2_box/logs/pull_${K}k_cf-513t.log" 2>&1 < /dev/null
log "the head of ${K}k runs on cf-513t, its puller logs to stage2_box/logs/pull_${K}k_cf-513t.log"
