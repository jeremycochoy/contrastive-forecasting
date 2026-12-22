#!/bin/bash
# cf#513, 2026-12-21: copy_saves_rep1c.sh for any elisa run (RUN and SHORT from the environment; S64 with the sphere, the order
# of about 15:4x UTC). The text of copy_saves_rep1c.sh (cf-513ar): the saves of [C] + L_rep from elisa to the box. The brief: "Copy each save from
# elisa to the box (the backbone files are in S3 and on elisa)." The trainer runs on elisa GPU 0 (runner 2); its s3_loop.sh copies
# each save to S3 and writes elisa_train/<run>/s3_record.tsv (time, key, size, md5 = the ETag). At the start, the files of the
# folder box_train/<run> go to the box (the md5 of each file on both sides). Then for each stop of STOPS, in order:
#   1. wait for the pair (backbone and optimizer file, the newest start) in s3_record.tsv, and for the 2 elisa files with the
#      size and the md5 of the record;
#   2. scp of each file to <name>.part on the box (the backbone first: follow_heads.sh sees a save at its optimizer file),
#      md5 on the box = the md5 of the record, then mv to <name>;
#   3. 2 lines "<time> <S3 key>" in $CF/<run>/s3_box_record.tsv (jobs_ar.sh reads it: in_s3), and an event line.
#   RUN=<run> SHORT=<short name> STOPS="<k> ..." setsid -f nohup bash copy_saves_ar.sh >> logs/copy_saves_<short>.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs; H=/workspace/cf513
RUN="${RUN:?}"; SHORT="${SHORT:?}"
E=$CF/elisa_train/$RUN; REC=$E/s3_record.tsv; D=$H/$RUN/checkpoints; OUT=$CF/$RUN/s3_box_record.tsv
B=root@151.237.25.16; P=24216; LABEL=cf-513ar; STOPS="${STOPS:-10 20 40 60 80}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) copy_saves_ar $SHORT: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
mkdir -p "$CF/$RUN"
log "start: stops $STOPS; the S3 record $REC"
# the run folder on the box: the files of box_train/<run> (no subfolder), each with its md5 on both sides. v2 (13:0x UTC, the
# move of [C] + L_rep to the box): the folder on the box also holds the saves, thus the check covers the files of elisa only.
F=$(cd "$CF/box_train/$RUN" && find . -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort | paste -sd' ')
timeout 600 rsync -a --exclude='*/' -e "ssh -p $P $O" "$CF/box_train/$RUN/" "$B:$H/$RUN/" < /dev/null || { log "FAIL: rsync of the run folder"; exit 2; }
a=$(cd "$CF/box_train/$RUN" && md5sum $F | md5sum | cut -c1-32); b=$(xa "cd $H/$RUN && md5sum $F | md5sum | cut -c1-32")
[ -n "$b" ] && [ "$a" = "$b" ] || { log "FAIL: the files of $H/$RUN: md5 MISMATCH elisa $a box $b"; exit 2; }
xa "mkdir -p $D $H/$RUN/logs $H/$RUN/heads" || { log "FAIL: no folders on the box"; exit 2; }
log "the run folder $H/$RUN on the box: the md5 of its $(wc -w <<< "$F") files match ($a)"
pair_of() {  # k: the newest backbone of stop k with its optimizer file in the record, or nothing
  python3 - "$REC" "$RUN" "$1" <<'PY'
import re, sys
rec, run, k = sys.argv[1:]
keys = {}
for line in open(rec):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 4:
        keys[f[1].rsplit("/", 1)[-1]] = (f[1], f[2], f[3])
found = []
for n in keys:
    m = re.fullmatch(re.escape(run) + r"(?:_r(\d+))?_" + k + r"k\.pth", n)
    if m and n[:-4] + "_optimizer.pth" in keys:
        found.append((int(m.group(1) or 1), n))
if found:
    n = max(found)[1]
    for x in (n, n[:-4] + "_optimizer.pth"):
        print(x, *keys[x])
PY
}
for k in $STOPS; do
  log "${k}k: wait for the pair in the S3 record and on elisa"
  while :; do
    lines=$(pair_of "$k")
    if [ "$(wc -l <<< "$lines")" = 2 ] && [ -n "$lines" ]; then
      ok=1
      while read -r name key size md5; do
        [ "$(stat -c %s "$E/checkpoints/$name" 2> /dev/null)" = "$size" ] || ok=0
      done <<< "$lines"
      [ "$ok" = 1 ] && break
    fi
    sleep 120
  done
  while read -r name key size md5; do
    m=$(md5sum "$E/checkpoints/$name" | cut -c1-32)
    [ "$m" = "$md5" ] || { log "FAIL: ${k}k: the md5 of $name on elisa $m, the record $md5"; ev "SAVE COPY FAIL $SHORT ${k}k: $name md5 elisa $m, S3 record $md5"; exit 2; }
    if [ "$(xa "md5sum $D/$name 2> /dev/null | cut -c1-32")" = "$md5" ]; then log "${k}k: $name on the box before, md5 = the record"; continue; fi
    for t in 1 2 3; do
      timeout 1800 scp -q $O -P "$P" "$E/checkpoints/$name" "$B:$D/$name.part" < /dev/null \
        && [ "$(T=300 xa "md5sum $D/$name.part | cut -c1-32")" = "$md5" ] && xa "mv $D/$name.part $D/$name" && break
      log "${k}k: try $t of $name failed"; sleep 30
    done
    [ "$(T=300 xa "md5sum $D/$name 2> /dev/null | cut -c1-32")" = "$md5" ] || { ev "SAVE COPY FAIL $SHORT ${k}k: $name after 3 tries"; exit 2; }
    log "${k}k: $name ($size bytes) on the box, md5 $md5 = the S3 record"
  done <<< "$lines"
  while read -r name key size md5; do printf '%s\t%s\n' "$(date -u '+%F %T')" "$key" >> "$OUT"; done <<< "$lines"
  ev "SAVE ON BOX $SHORT ${k}k: $(head -n 1 <<< "$lines" | cut -d' ' -f1) and its optimizer file from elisa, md5 = the S3 ETag"
done
log "end: all stops"
