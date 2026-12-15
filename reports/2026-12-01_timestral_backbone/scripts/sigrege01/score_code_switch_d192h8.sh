#!/bin/bash
# cf#513, 2026-12-15, on cf-513v: the scores of the d192h8 run from 20k on use code 384eda78 (the order of the
# orchestrator of about 12:43 UTC, after gate 2). The 10k stop keeps code 04a7ce72 (its head trained on it). A score
# loop with STOPS=10 scores 10k with code 04a7ce72. This script waits for the 2 summaries of 10k (or 3 failed tries of
# each), stops that loop, sets SCORE_CODE=code_384eda78 in score.env, and starts a score loop with STOPS="20 40 60 80".
#   setsid -f nohup bash /workspace/cf513/score_code_switch_d192h8.sh >> <run folder>/logs/score_code_switch.log 2>&1 < /dev/null
set -uo pipefail
R=/workspace/cf513/timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; NEW=/workspace/cf513/code_384eda78
log() { echo "$(date -u +%FT%TZ) switch: $*"; }
done10() {  # each 10k label has a summary or 3 tries
  local l
  for l in b4 b4_c1024; do
    [ -s "$R/eval/10k/${l}_04a7ce72/gift_eval_results/summary.txt" ] || [ "$(cat "$R/eval/10k/${l}_04a7ce72/tries" 2> /dev/null || echo 0)" -ge 3 ] || return 1
  done
}
log "start: wait for the 2 scores of 10k with code 04a7ce72"
until done10; do sleep 60; done
while pgrep -f "python3 .*/[s]core[.]py --backbone $R/" > /dev/null; do sleep 30; done
log "10k: $(ls "$R"/eval/10k/*_04a7ce72/gift_eval_results/summary.txt 2> /dev/null | wc -l) of 2 summaries"
for p in $(pgrep -f '^bash score_loop[.]sh'); do
  [ "$(readlink /proc/$p/cwd)" = "$R" ] && kill "$p" && log "the score loop of 10k (pid $p) stopped"
done
sed -i "s#^SCORE_CODE=.*#SCORE_CODE=$NEW#" "$R/score.env" && log "score.env: $(grep '^SCORE_CODE=' "$R/score.env")"
cd "$R" && (STOPS="20 40 60 80" setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null)
sleep 3; log "end: $(tail -n 1 "$R/logs/score_loop.log")"
