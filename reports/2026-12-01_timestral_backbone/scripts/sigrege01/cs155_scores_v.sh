#!/bin/bash
# cf#513, 2026-12-15: the 2 scores of the cs 155k stop go to cf-513v (vast 65868624). The order of the orchestrator,
# 12:03 UTC: the trainer of the d192h8 run keeps cf-513ah alone after the cs head ends. The score loop of the cs run on
# cf-513ah ended at 12:08 (score_stop). Steps:
#   1. wait for heads/155k.done on cf-513ah (the head of D2Z 15k, code 04a7ce72);
#   2. wait for the head final on elisa (pull_head_box.sh 155 of cf-513ah), with the md5 of the file on cf-513ah;
#   3. check that the 155k backbone of cf-513v has the md5 of the backbone on cf-513ah; copy the head final to the same
#      path on cf-513v (<name>.part, the md5 check, mv); write heads/155k.done there (the same 2 lines);
#   4. SCORE_CODE=code_04a7ce72 in score.env of the cs folder on cf-513v; start score_loop.sh there with STOPS=155;
#   5. wait for the S3 record of the head final and one more poll of the puller of cf-513ah (PULL_A, its PID); stop that
#      puller; start pull_head_box.sh 155 of cf-513v (LABEL cf-513v, SHA 04a7ce72).
#   PULL_A=<pid> bash cs155_scores_v.sh >> $CF/cs160_head/logs/cs155_scores_v.log 2>&1
set -uo pipefail
RUN=timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth; CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513; R=$H/$RUN
A=root@182.165.181.89; AP=40006; V=root@180.189.55.43; VP=27377; L=$CF/$RUN; LOGS=$CF/cs160_head/logs; PULL_A="${PULL_A:?}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout 300 ssh -n $O -p $AP $A "$@"; }
xv() { timeout 300 ssh -n $O -p $VP $V "$@"; }
log() { echo "$(date -u +%FT%TZ) cs155_v: $*"; }
log "start: the scores of the 155k stop of $RUN go to cf-513v"
# 1. the head ends on cf-513ah
until lines=$(xa "cat $R/heads/155k.done 2> /dev/null") && [ -n "$lines" ]; do sleep 60; done
save=$(sed -n 's/^save //p' <<< "$lines"); head=$(sed -n 's/^head //p' <<< "$lines")
[ -n "$save" ] && [ -n "$head" ] || { log "ABORT: 155k.done of cf-513ah: '$lines'"; exit 2; }
log "155k.done on cf-513ah: save $save, head $head"
# 2. the head final on elisa
m_a=$(xa "md5sum $head" | cut -d' ' -f1); here="$L/heads/checkpoints/$(basename "$head")"
[ -n "$m_a" ] || { log "ABORT: no md5 of the head final on cf-513ah"; exit 2; }
until [ -s "$here" ] && [ "$(md5sum < "$here" | cut -d' ' -f1)" = "$m_a" ]; do sleep 60; done
log "the head final on elisa, md5 $m_a"
# 3. the backbone check, the head final and 155k.done on cf-513v
s_a=$(xa "md5sum $save" | cut -d' ' -f1); s_v=$(xv "md5sum $save" | cut -d' ' -f1)
[ -n "$s_a" ] && [ "$s_a" = "$s_v" ] || { log "ABORT: the 155k backbone differs (cf-513ah '$s_a', cf-513v '$s_v')"; exit 2; }
log "the 155k backbone of cf-513v = the backbone of cf-513ah, md5 $s_v"
xv "mkdir -p $(dirname "$head")" || { log "ABORT: no heads folder on cf-513v"; exit 2; }
timeout 900 scp -q -P $VP $O "$here" "$V:$head.part" || { log "ABORT: the scp to cf-513v failed"; exit 2; }
m_v=$(xv "md5sum $head.part" | cut -d' ' -f1)
[ "$m_v" = "$m_a" ] || { log "ABORT: the copy on cf-513v has md5 '$m_v'"; xv "rm -f $head.part"; exit 2; }
xv "mv $head.part $head && printf 'save %s\nhead %s\n' $save $head > $R/heads/155k.tmp && mv $R/heads/155k.tmp $R/heads/155k.done" \
  || { log "ABORT: the move on cf-513v failed"; exit 2; }
log "the head final on cf-513v, md5 $m_v; heads/155k.done: $(xv "cat $R/heads/155k.done" | tr '\n' ' ')"
# 4. the score loop on cf-513v
xv "cd $R && sed -i 's#^SCORE_CODE=.*#SCORE_CODE=$H/code_04a7ce72#' score.env && grep '^SCORE_CODE=' score.env && test -d $H/code_04a7ce72" \
  || { log "ABORT: score.env of cf-513v"; exit 2; }
xv "cd $R && rm -f score_stop && STOPS=155 setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null"
sleep 20
log "score loop of cf-513v: $(xv "tail -n 1 $R/logs/score_loop.log")"
# 5. the pullers
key="manual/cf_runs/cf-513/$RUN/heads/$(basename "$head")"
until grep -q -F "$key" "$L/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
log "S3 holds the head final ($key)"
n0=$(grep -c ' poll: ' "$LOGS/pull_155k_cf-513ah.log")
until [ "$(grep -c ' poll: ' "$LOGS/pull_155k_cf-513ah.log")" -gt "$n0" ]; do sleep 30; done
if tr '\0' '\n' < "/proc/$PULL_A/environ" 2> /dev/null | grep -q -x "BOX=$A"; then
  kill "$PULL_A"; echo "$(date -u +%FT%TZ) stopped by the runner: the scores of 155k run on cf-513v" >> "$LOGS/pull_155k_cf-513ah.log"
  log "the puller of cf-513ah (pid $PULL_A) stopped after its last pull"
else
  log "the puller of cf-513ah (pid $PULL_A) does not run"
fi
(cd "$CF/runner" && BOX=$V PORT=$VP RUN=$RUN LABEL=cf-513v SHA=04a7ce72 setsid -f nohup bash pull_head_box.sh 155 \
  >> "$LOGS/pull_155k_cf-513v.log" 2>&1 < /dev/null)
log "end: the puller of cf-513v started (log $LOGS/pull_155k_cf-513v.log)"
