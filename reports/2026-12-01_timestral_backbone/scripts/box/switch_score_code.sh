#!/bin/bash
# Put a second score code on the box of cf#513, and point the score loop of a run at it (cf#513: the
# reviewed score code f1038995, with --decode b4 and --decode advance; the run trains on its own code).
#   1. The code folder $CF/$SCORE (a frozen snapshot of the sha, no experiments/) to $H/$SCORE: a copy
#      of the run code of the box is the basis, then rsync --delete, then the md5 check of the tree.
#   2. The score loop of the run: it stops only when no score.py of the run runs. Then score_loop.sh
#      of the tools goes to the run folder (md5 check), score.env gets SCORE_CODE, DECODES and
#      DECODE_FLAG=1 (a new file, then a rename), and the loop starts again. The copies on elisa
#      ($CF/box_train/<run>) get the same 2 files.
# The score loop of the run is the session leader "bash score_loop.sh" with the run folder as its
# folder: the script stops no loop of another run of the box. When no loop of the run runs (a run
# that start_run.sh did not start yet), the script changes the 2 files and starts no loop.
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> SCORE=code_<sha8> DECODES="b4 advance" bash switch_score_code.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; SCORE="${SCORE:?}"; DECODES="${DECODES:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 600 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
R=$H/$RUN
[ -d "$CF/$SCORE" ] || fail "no $CF/$SCORE"
[ -z "$(git -C "$CF/$SCORE" status --porcelain)" ] || fail "$CF/$SCORE has changes"
run_code=$(sed -n 's|^CODE=||p' "$CF/box_train/$RUN/run.env")
x "[ -d $H/$SCORE ] || cp -a $run_code $H/$SCORE" || fail "no basis copy on the box"
timeout 3600 rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -p $PORT $OPTS" "$CF/$SCORE/" "$BOX:$H/$SCORE/" < /dev/null || fail "rsync of $SCORE failed"
a=$(cd "$CF/$SCORE" && bash -c "$SUMS"); b=$(x "cd $H/$SCORE && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H/$SCORE md5 MISMATCH $a $b"
log "$H/$SCORE md5 match $a (commit $(git -C "$CF/$SCORE" rev-parse HEAD))"
[ "$(x "pgrep -c -f 'python3 .*[s]core[.]py --backbone $R/' || true")" = 0 ] || fail "a score of $RUN runs: try again later"
loop_of_run() {  # the PID of the score loop of the run folder $R, or nothing
  x "for p in \$(pgrep -f '^bash score_loop.sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = '$R' ] && [ \"\$(ps -o sid= -p \$p | tr -d ' ')\" = \"\$p\" ] && echo \$p; done; true"
}
pid=$(loop_of_run)
if [ -n "$pid" ]; then
  x "kill $pid; sleep 1"
  [ -z "$(loop_of_run)" ] || fail "the score loop $pid of $RUN still runs"
  log "score loop $pid of $RUN stopped"
else
  log "no score loop of $RUN runs: the files change, and no loop starts"
fi
cp "$HERE/run_folder/score_loop.sh" "$CF/box_train/$RUN/score_loop.sh"
printf '# cf#513, %s: the score code and the decodes of score_loop.sh, read again at each pass. The results go\n# to eval/<k>k/<decode>_<sha8 of SCORE_CODE>/gift_eval_results/ (--out). DECODE_FLAG=1 gives score.py --decode <decode>.\nSCORE_CODE=%s\nDECODES="%s"\nDECODE_FLAG=1\n' \
  "$(date -u +%FT%TZ)" "$H/$SCORE" "$DECODES" > "$CF/box_train/$RUN/score.env"
for f in score_loop.sh score.env; do
  timeout 120 rsync -a -e "ssh -p $PORT $OPTS" "$CF/box_train/$RUN/$f" "$BOX:$R/$f.new" < /dev/null || fail "copy of $f failed"
  [ "$(md5sum < "$CF/box_train/$RUN/$f" | cut -c1-32)" = "$(x "md5sum < $R/$f.new" | cut -c1-32)" ] || fail "$f md5 MISMATCH"
  x "mv $R/$f.new $R/$f" || fail "mv of $f failed"
  log "$R/$f md5 match"
done
if [ -n "$pid" ]; then
  x "cd $R && setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null"; sleep 3
  log "score loop of $RUN started again: $(loop_of_run)"
fi
x "cat $R/score.env | grep -v '^#'"
