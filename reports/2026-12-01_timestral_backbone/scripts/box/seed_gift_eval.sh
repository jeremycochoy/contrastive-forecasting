#!/bin/bash
# Fill /workspace/gift-eval-data on a box from the Hub before (or during) setup_box.sh, because the elisa uplink is
# full (11-27 15:00 UTC: an S3 job of another session takes ~6.5 of ~7.5 MB/s, so 1.6 GB took ~30 min per box).
# The 175 files of the elisa copy that the Hub has (Salesforce/GiftEval at the revision of the elisa copy, the same
# paths and sizes; gift_eval_hub_tree.json) come from the Hub to /workspace/gift-seed, anonymously (a public dataset).
# Only the files that are not in /workspace/gift-eval-data with the right size come (a second run is cheap).
# Then each one moves to /workspace/gift-eval-data only where no file exists yet (mv -n). The rsync of setup_box.sh
# then finds a basis file and sends only checksums. It still copies the rest (download.log, .cache) and its md5 check
# of the full tree against elisa stays the gate. No script of the run changes.
#   BOX=root@<ip> BOX_PORT=<port> bash seed_gift_eval_r1.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"
REV=30841734ac5cfddbd0c3bad6d09d2b6b32becbb0
LIST="${LIST:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gift_eval_files.tsv}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
timeout 120 scp -P "$PORT" $O "$LIST" "$BOX:/workspace/gift_eval_files.tsv" || { log "ABORT: no list on the box"; exit 2; }
log "seed start"
timeout 1800 ssh -n -p "$PORT" $O "$BOX" "
set -u
mkdir -p /workspace/gift-seed && cd /workspace/gift-seed || exit 2
grep -v -P '^download\.log\t' /workspace/gift_eval_files.tsv | while IFS=\$'\\t' read -r p s; do [ \"\$(stat -c %s \"/workspace/gift-eval-data/\$p\" 2>/dev/null)\" = \"\$s\" ] && continue; mkdir -p \"\$(dirname \"\$p\")\"; echo \"\$p\"; done |
  xargs -P 8 -I{} curl -sfL --retry 5 --retry-delay 3 -o '{}' 'https://huggingface.co/datasets/Salesforce/GiftEval/resolve/$REV/{}'
bad=0
while IFS=\$'\t' read -r p s; do
  [ \"\$p\" = download.log ] && continue
  [ \"\$(stat -c %s \"\$p\" 2>/dev/null)\" = \"\$s\" ] || [ \"\$(stat -c %s \"/workspace/gift-eval-data/\$p\" 2>/dev/null)\" = \"\$s\" ] || { echo \"size mismatch: \$p\"; bad=\$((bad+1)); }
done < /workspace/gift_eval_files.tsv
echo \"downloaded: \$(find . -type f | wc -l) files, \$(du -sm . | cut -f1) MB, size mismatches: \$bad\"
moved=0; kept=0
for f in \$(find . -type f -printf '%P\n'); do
  mkdir -p \"/workspace/gift-eval-data/\$(dirname \"\$f\")\"
  if [ -e \"/workspace/gift-eval-data/\$f\" ]; then kept=\$((kept+1)); else mv -n \"\$f\" \"/workspace/gift-eval-data/\$f\" && moved=\$((moved+1)); fi
done
echo \"moved \$moved, kept \$kept (already there)\"
cd /workspace && rm -rf /workspace/gift-seed
"
log "seed end (rc $?)"
