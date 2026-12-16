#!/bin/bash
# cf#513, 2026-12-15: the head dispatcher of the d192h8 run. The order of the orchestrator of 12:29 UTC: "The heads go to
# the first free head GPU". QUEUE: the stops in the order of their saves. BOXES ($ST/boxes.txt): lines
# "<label> <ssh target> <port>" in order of preference (a line added later joins at the next poll).
# Each POLL s, the oldest waiting stop whose pair is in S3 (the elisa record of the puller of the trainer) goes to the
# first box of BOXES that is free:
#   free = its setup is READY (cf-513v: the run folder is there), no follow_heads.sh and no train_head.py run on it.
# The start of a stop on a box:
#   1. seed_save_to_head_box.py: the pair from S3 into checkpoints/ of the run on the box (each ETag checked);
#   2. follow_heads.sh with STOPS=<k>: the head of D2Z 15k, code 04a7ce72, the Hub with 4 chunks in flight (run.env).
#      The score loop of the run on the box (all stops) scores it beside the next head; one starts if none runs there;
#   3. pull_head_box.sh <k> on elisa (LABEL, SHA 04a7ce72): the head final to S3, the 2 scores to elisa.
# It prints one line for each START and FAILED. A box with a FAILED start takes no more stops. It ends when all stops
# have started, or at the file stop_dispatch_d192h8 in this folder.
# v2 (the order of the orchestrator of about 12:43 UTC, after gate 2): the heads and the scores from 20k on use code
# 384eda78 (NEW_CODE). A box takes a stop only when: $L/code_<sha8>_<label>.log has MATCH (the md5 of the tree),
# $L/gate2_<label>.log has "GATE 2: PASS" (gate 2 on the GPU of that box), and HEAD_CODE of run.env on the box is
# NEW_CODE. SCORE_CODE of score.env must be NEW_CODE too, but on cf-513v: there score_code_switch_d192h8.sh sets it after
# the 2 scores of 10k (code 04a7ce72). pull_head_box.sh gets the sha8 of NEW_CODE.
# v3 (the order of the orchestrator of about 13:08 UTC: up to 2 heads at once on cf-513ai, whose GPU is busy 33 % of
# the time): the 4th field of a line of BOXES is the count of heads at one time on that box (default 1). A box takes
# one more stop when: it runs fewer heads than that count, its GPU has HEAD_MEM MiB free or more (one head of the run
# on code 384eda78 holds 10.8 GB), and, for a second head, no score runs or waits on it (2 heads and a score may not
# fit in the 24 GB of an RTX 4090). The heads of a box: its follower main loops, or its train_head.py processes when
# there are more of them.
# v4 (the order of the orchestrator of about 13:15 UTC, after the 429 retries grew at 13:46 and 13:51-14:00): a second
# head on a box reads the Hub with the token of the second account when the box has /root/.cf513_hf_token2 (root
# only): the follower gets HF_TOKEN_FILE of that file (run.env of the box takes HF_TOKEN_FILE from the environment).
#   setsid -f nohup bash head_dispatch_d192h8_v4.sh >> $CF/rep0_scratch/logs/dispatch_d192h8.log 2>&1 < /dev/null
set -uo pipefail
RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; CF=/home/jupyter/cf_runs/cf-513; PY=/home/jupyter/rnd/.venv/bin/python3
HERE=$CF/runner; L=$CF/rep0_scratch/logs; ST=$L/dispatch_d192h8; BOXES=$ST/boxes.txt
QUEUE="${QUEUE:-20 40 60 80}"; POLL="${POLL:-60}"; R=/workspace/cf513/$RUN
NEW_CODE="${NEW_CODE:-/workspace/cf513/code_384eda78}"; NEW_SHA=$(basename "$NEW_CODE"); NEW_SHA=${NEW_SHA#code_}
HEAD_MEM="${HEAD_MEM:-12000}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$ST"; touch "$ST/assigned.txt"
log() { echo "$(date -u +%FT%TZ) dispatch: $*"; }
in_s3() { grep -q -E "/${RUN}_(r[0-9]+_)?${1}k_optimizer\.pth$" "$CF/$RUN/s3_box_record.tsv" 2> /dev/null; }
ready() { [ "$1" = cf-513v ] || grep -q "READY" "$L/setup_hub_head_$1.log" 2> /dev/null; }
code_ok() {  # label box port: the checks of v2
  grep -q " MATCH" "$L/code_${NEW_SHA}_$1.log" 2> /dev/null && ! grep -q "MISMATCH" "$L/code_${NEW_SHA}_$1.log" || return 1
  grep -q "GATE 2: PASS" "$L/gate2_$1.log" 2> /dev/null || return 1
  local got; got=$(timeout 60 ssh -n $O -p "$3" "$2" "cd $R && source run.env && source score.env && echo \"\$HEAD_CODE \$SCORE_CODE\"" 2> /dev/null)
  [ "${got%% *}" = "$NEW_CODE" ] || return 1
  [ "$1" = cf-513v ] || [ "${got#* }" = "$NEW_CODE" ]
}
state_on() {  # "<heads> <free MiB> <scores running> <scores waiting>" of the box, or nothing at no answer
  timeout 60 ssh -n $O -p "$2" "$1" 'f=0; for p in $(pgrep -f "^bash follow_heads[.]sh"); do pp=$(ps -o ppid= -p $p | tr -d " ");
    [ "$(ps -o args= -p $pp 2> /dev/null)" = "bash follow_heads.sh" ] || f=$((f + 1)); done
    h=$(pgrep -c -f "python3 .*/[t]rain_head[.]py " || true); [ "$h" -gt "$f" ] && f=$h
    m=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1 | tr -d " " | awk -F, "{print \$1 - \$2}")
    s=$(pgrep -c -f "python3 .*/[s]core[.]py " || true); w=0
    for d in '"$R"'/heads/*k.done; do [ -e "$d" ] || continue; k=$(basename "$d" .done)
      for l in b4 b4_c1024; do ls '"$R"'/eval/$k/${l}_[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]/gift_eval_results/summary.txt > /dev/null 2>&1 && continue
        t=$(cat '"$R"'/eval/$k/${l}_[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]/tries 2> /dev/null | sort -n | tail -n 1); [ "${t:-0}" -ge 3 ] || w=$((w + 1)); done; done
    echo "$f $m $s $w"' 2> /dev/null
}
log "start (v4, heads and scores on $NEW_SHA, heads at one time: $(awk '{print $1":"($4 ? $4 : 1)}' "$BOXES" | paste -sd' ')): $RUN, queue $QUEUE"
while [ ! -e "$HERE/stop_dispatch_d192h8" ]; do
  left=""; for k in $QUEUE; do grep -q -x "$k" "$ST/assigned.txt" || left="$left $k"; done
  [ -n "$left" ] || { log "end: all stops started"; exit 0; }
  k=""; for s in $left; do in_s3 "$s" && { k=$s; break; }; done
  if [ -n "$k" ]; then
    while read -r label box port cap; do
      [ -n "${label:-}" ] && [ ! -e "$ST/$label.broken" ] && ready "$label" || continue
      read -r heads free running waiting <<< "$(state_on "$box" "$port")"
      [[ "${heads:-x}${free:-x}${running:-x}${waiting:-x}" =~ ^[0-9]+$ ]] || continue
      [ "$heads" -lt "${cap:-1}" ] && [ "$free" -ge "$HEAD_MEM" ] || continue
      [ "$heads" = 0 ] || { [ "$running" = 0 ] && [ "$waiting" = 0 ]; } || continue
      if ! code_ok "$label" "$box" "$port"; then
        [ -e "$ST/$label.nocode" ] || { log "WAIT $label: no checked code $NEW_SHA, no gate 2 PASS, or not the code in run.env"; touch "$ST/$label.nocode"; }
        continue
      fi
      rm -f "$ST/$label.nocode"
      log "${k}k to $label: the pair from S3"
      if ! timeout 1800 "$PY" "$HERE/seed_save_to_head_box.py" "$RUN" "$box" "$port" "$k" >> "$ST/${label}_${k}k_start.log" 2>&1; then
        log "FAILED $label ${k}k: the seed: $(tail -n 1 "$ST/${label}_${k}k_start.log" | cut -c1-160)"; touch "$ST/$label.broken"; continue
      fi
      out=$(timeout 180 ssh -n $O -p "$port" "$box" "cd $R && mkdir -p logs heads results eval \
        && { [ $heads -lt 1 ] || [ ! -s /root/.cf513_hf_token2 ] || { export HF_TOKEN_FILE=/root/.cf513_hf_token2; echo 'token: the second account'; }; } \
        && (STOPS=$k setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) \
        && { for p in \$(pgrep -f '^bash score_loop[.]sh'); do readlink /proc/\$p/cwd; done | grep -q -x $R \
             || (setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); } \
        && sleep 30 && tail -n 4 logs/follow_heads.log" 2>&1)
      echo "$out" >> "$ST/${label}_${k}k_start.log"
      if ! grep -q "heads: start: $RUN, stops $k" <<< "$out"; then
        log "FAILED $label ${k}k: no start of the follower: $(tail -n 1 <<< "$out" | cut -c1-160)"; touch "$ST/$label.broken"; continue
      fi
      echo "$k" >> "$ST/assigned.txt"
      (cd "$HERE" && BOX=$box PORT=$port RUN=$RUN LABEL=$label SHA=$NEW_SHA setsid -f nohup bash pull_head_box.sh "$k" \
        >> "$L/pull_${k}k_$label.log" 2>&1 < /dev/null)
      tok=$(grep -q "token: the second account" <<< "$out" && echo ", the token of the second account" || echo "")
      log "START $label ${k}k: the head (D2Z 15k, code $NEW_SHA) and its 2 scores, beside $heads head(s), $free MiB free$tok; elisa puller log pull_${k}k_$label.log"
      break
    done < "$BOXES"
  fi
  sleep "$POLL"
done
log "the stop file: end"
