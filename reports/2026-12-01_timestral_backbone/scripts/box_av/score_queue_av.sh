#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 14:40 UTC: split the heads and the scores, a score reads no pretrain data):
# the score runner of one box. cf-513bg trains the heads (jobs_box3.sh, HEADS_ONLY=1). This script waits for the end of the trainer of
# its box (WAIT_RUN: supervise.log "stop file, end"), then takes, in the order of logs/score_queue.txt (lines "<run> <k> <score sha8>"),
# the first item whose head final and its optimizer file are in S3 and that no other box took (the claim: mkdir of
# logs/claims/scoreq_<run>_<k>k). For an item: the score code on the box (copy_code_tar_av.sh, md5 MATCH), the run folder (run.env,
# score.env, score_one.sh of elisa when the box has none), the backbone pair from S3 (seed_save_to_head_box.py), the head final and its
# optimizer file from S3 (ETag = md5), heads/<k>k.done, the stop puller (pull_head_v4.sh: the scores to elisa with the 97-row check,
# then STOP COMPLETE), then score_one.sh for each label in turn on GPU 0 (a label is skipped when elisa has its 97 rows).
#   WAIT_RUN=<run> setsid -f nohup bash score_queue_av.sh <be|bh|bg> >> logs/score_queue_<x>.log 2>&1 < /dev/null
# 2026-12-23 21:0x UTC (the order of the orchestrator of 20:5x UTC: the scores go to the queue on cf-513be and on the free GPUs): the box
# cf-513bj, QGPU=<g> (the GPU of the scores, default 0), QSKIP=<regex> (the runs that this box skips, for example _ab06_gru on an RTX
# 5090: the GRU scores need more memory), a lock for each box around the setup of an item (2 runners on one box: one code copy and one
# seed at a time), and the puller log with the labels of the item.
set -uo pipefail
X=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
case $X in
  be) B=root@204.244.133.155; P=33917;; bh) B=root@70.69.196.44; P=17065;; bg) B=root@72.19.63.172; P=50255;; bc) B=root@31.13.216.156; P=41568;; bj) B=root@76.100.228.184; P=23352;; bi) B=root@174.78.228.101; P=41004;;
  *) echo "be, bh or bg"; exit 2;;
esac
LABEL=cf-513$X; Q=$L/score_queue.txt; LABELS="ts ts_c8192 ts_c1024"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) score_queue $X: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
head_keys() {  # run k: the S3 keys of the head final and its optimizer file (one line each), or nothing
  "$PY" - "$1" "$2" << 'PYEOF'
import re, sys
import boto3
run, k = sys.argv[1], sys.argv[2]
s3 = boto3.client("s3", region_name="us-west-2")
pre = f"manual/cf_runs/cf-513/{run}/heads/"
want = re.compile(re.escape(run) + r"(?:_r\d+)?_" + k + r"k_resblock(?:_r\d+)?_final(_optimizer)?\.pth")
keys = []
for page in s3.get_paginator("list_objects_v2").paginate(Bucket="model.artifacts", Prefix=pre):
    keys += [o["Key"] for o in page.get("Contents", []) if want.fullmatch(o["Key"][len(pre):])]
fin = sorted(x for x in keys if x.endswith("_final.pth")); opt = sorted(x for x in keys if x.endswith("_final_optimizer.pth"))
if fin and opt:
    print(fin[-1]); print(opt[-1])
PYEOF
}
on_elisa() {  # run k label sha: 0 when elisa has the 97 rows of the score
  [ "$(wc -l < "$CF/$1/eval/${2}k/${3}_$4/gift_eval_results/all_results.csv" 2> /dev/null || echo 0)" = 98 ]
}
if [ -n "${WAIT_RUN:-}" ]; then
  log "start: wait for the end of the trainer $WAIT_RUN on $LABEL"
  until [ "$(xa "grep -c 'stop file, end' $H/$WAIT_RUN/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 120; done
  log "the trainer has ended"
fi
while :; do
  item=""; left=0
  while read -r run k sha labs; do
    [ -n "$run" ] || continue
    [ -n "${QSKIP:-}" ] && [[ $run =~ $QSKIP ]] && continue
    cl="$L/claims/scoreq_${run}_${k}k${labs:+_${labs//,/_}}"; [ -d "$cl" ] && continue
    left=$((left + 1))
    keys=$(head_keys "$run" "$k"); [ -n "$keys" ] || continue
    mkdir "$cl" 2> /dev/null || continue
    echo "$LABEL $(date -u +%FT%TZ)" > "$L/claims/scoreq_${run}_${k}k${labs:+_${labs//,/_}}/box" 2> /dev/null || echo "$LABEL $(date -u +%FT%TZ)" > "$L/claims/scoreq_${run}_${k}k/box"; item="$run $k $sha ${labs:-}"; break
  done < <(grep -v '^#' "$Q")
  if [ -z "$item" ]; then
    [ "$left" = 0 ] && { ev "SCORE QUEUE END $LABEL: no item left"; exit 0; }
    sleep 120; continue
  fi
  read -r run k sha labs <<< "$item"; R=$H/$run; D=$CF/box_train/$run; ITEM_LABELS=${labs:+${labs//,/ }}; ITEM_LABELS=${ITEM_LABELS:-$LABELS}
  log "item: $run ${k}k (score code $sha)"
  exec 9> "$L/claims/setup_$X.lock"; flock 9
  if [ "$(xa "[ -d $H/code_$sha ] && echo yes")" != yes ]; then
    BOX=$B PORT=$P SHA8=$sha timeout 1800 bash "$W/copy_code_tar_av.sh" >> "$L/code_${sha}_$LABEL.log" 2>&1
    tail -n 1 "$L/code_${sha}_$LABEL.log" | grep -q MATCH || { ev "SCORE QUEUE PROBLEM $LABEL: no code $sha"; exit 2; }
  fi
  xa "mkdir -p $R/checkpoints $R/heads/checkpoints $R/logs $R/eval"
  for f in run.env score.env score_one.sh; do
    [ "$(xa "[ -s $R/$f ] && echo yes")" = yes ] || scp -q -P "$P" $O "$D/$f" "$B:$R/$f"
  done
  [ "$(xa "grep -c '^SCORE_CODE=/workspace/cf513/code_$sha\$' $R/score.env")" = 1 ] || { ev "SCORE QUEUE PROBLEM $LABEL: score.env of $run is not code $sha"; exit 2; }
  save=$(xa "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  if [ -z "$save" ]; then
    timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$run" "$B" "$P" "$k" >> "$L/seed_$LABEL.log" 2>&1
    save=$(xa "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
    [ -n "$save" ] || { ev "SCORE QUEUE PROBLEM $LABEL: no ${k}k save of $run from S3"; exit 2; }
  fi
  keys=$(head_keys "$run" "$k")
  ok=$("$PY" - "$B" "$P" "$R" $keys << 'PYEOF'
import shlex, sys
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
box = S.Box(sys.argv[1], int(sys.argv[2])); R = sys.argv[3]
client = boto3.client("s3", region_name="us-west-2", config=S.signing_config())
good = 0
for key in sys.argv[4:]:
    path = f"{R}/heads/checkpoints/{key.rsplit('/', 1)[1]}"
    held = S.head(client, key)
    if S.box_etag(box, path) != held:
        S.curl_on_box(box, f"-o {shlex.quote(path)}", S.get_url(client, key))
    good += S.box_etag(box, path) == held
print(good)
PYEOF
)
  [ "$ok" = 2 ] || { ev "SCORE QUEUE PROBLEM $LABEL: the head files of $run ${k}k from S3 ($ok of 2 with ETag = md5)"; exit 2; }
  hfin=$(head -n 1 <<< "$keys"); hfin=${hfin##*/}
  xa "[ -s $R/heads/${k}k.done ] || printf 'save %s\nhead %s\n' $R/checkpoints/$save.pth $R/heads/checkpoints/$hfin > $R/heads/${k}k.done"
  flock -u 9
  (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$sha LABELS="$ITEM_LABELS" SLEEP=240 EVENTS=$L/events.log \
    setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_$X${labs:+_${labs//,/_}}.log" 2>&1 < /dev/null)
  ev "SCORE QUEUE START $LABEL: $run ${k}k (code $sha), the scores $ITEM_LABELS on GPU ${QGPU:-0}"
  for c in $ITEM_LABELS; do
    on_elisa "$run" "$k" "$c" "$sha" && { log "$run ${k}k $c: on elisa before: skip"; continue; }
    xa "rm -f $R/eval/${k}k/${c}_$sha/end; cd $R && CUDA_VISIBLE_DEVICES=${QGPU:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_one.sh $k $c >> logs/score_loop.log 2>&1 < /dev/null"
    log "$run ${k}k $c: started"
    until e=$(xa "cat $R/eval/${k}k/${c}_$sha/end 2> /dev/null"); [ -n "$e" ]; do sleep 60; done
    log "$run ${k}k $c: $e"
    [ "$e" = ok ] || ev "SCORE FAILED $LABEL: $run ${k}k $c ($e)"
  done
done
