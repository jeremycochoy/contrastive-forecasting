#!/bin/bash
# cf#513, 2026-12-25 (Plan B of the orchestrator, about 18:00 UTC): the 3 scores of the 130k stop of [L9-Fixed] on elisa GPU 1, one after the
# other, the context 32,768 first. In order: the _r2_130k backbone from S3 to $ES/checkpoints/ (md5 = the ETag); the wait for the 130k head
# final on elisa ($CF/<run>/heads/checkpoints/, the puller of cf-513bm) with the md5 of cf-513bm (the file HEAD_MD5 of the runner);
# score_elisa.sh ts, ts_c8192, ts_c1024; the copies of the results to $CF/<run>/results_box/ and $CF/<run>/eval/130k/ (as the boxes);
# the events SCORE END and STOP COMPLETE 130k.
#   setsid -f nohup bash scores_130k_elisa.sh >> logs/scores_130k_elisa.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN; ES=$E/elisa_scores; G=1
log() { echo "$(date -u +%FT%TZ) scores_130k_elisa: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
SAVE=$ES/checkpoints/${RUN}_r2_130k.pth; HEAD=$E/heads/checkpoints/${RUN}_r2_130k_resblock_final.pth
mkdir -p "$ES/checkpoints" "$ES/logs"
for t in 1 2 3; do
  [ -s "$SAVE" ] && break
  /home/jupyter/rnd/.venv/bin/python3 - "$RUN" "$SAVE" << 'PY' && break
import hashlib, os, sys
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
run, path = sys.argv[1:]
key = f"manual/cf_runs/cf-513/{run}/ckpt/{os.path.basename(path)}"
client = boto3.client("s3", region_name=S.REGION)
etag = client.head_object(Bucket=S.BUCKET, Key=key)["ETag"].strip('"')
client.download_file(S.BUCKET, key, path + ".part")
h = hashlib.md5()
with open(path + ".part", "rb") as f:
    for c in iter(lambda: f.read(8 << 20), b""):
        h.update(c)
if h.hexdigest() != etag:
    raise SystemExit(f"{key}: md5 {h.hexdigest()} != ETag {etag}")
os.rename(path + ".part", path)
print(f"{key}: on elisa, md5 {etag} = the ETag")
PY
  sleep 30
done
[ -s "$SAVE" ] || { ev "SCORE FAILED $RUN 130k on elisa: no _r2_130k backbone from S3"; exit 2; }
log "the backbone: $SAVE"
until [ -s "$W/HEAD_MD5" ] && [ -s "$HEAD" ] && [ "$(md5sum < "$HEAD" | cut -c1-32)" = "$(cat "$W/HEAD_MD5")" ]; do sleep 30; done
log "the head final on elisa: $HEAD (md5 $(cat "$W/HEAD_MD5") = cf-513bm)"
for label in ts ts_c8192 ts_c1024; do
  bash "$W/score_elisa.sh" 130 "$label" "$SAVE" "$HEAD" "$G" >> "$ES/logs/score_elisa.log" 2>&1
  line=$(grep "SCORE END 130k $label:" "$ES/logs/score_elisa.log" | tail -n 1 | cut -c1-300)
  if grep -q ': ok ' <<< "$line"; then
    mkdir -p "$E/results_box" "$E/eval/130k"
    cp -p "$ES/results/score_${RUN}_r2_130k_${label}_756450d0.txt" "$E/results_box/"
    rsync -a "$ES/eval/130k/${label}_756450d0" "$E/eval/130k/"
    ev "SCORE END $RUN 130k $label on elisa GPU 1: ${line#*: SCORE END 130k $label: }"
  else
    ev "SCORE FAILED $RUN 130k $label on elisa: $line"
  fi
done
sc=$(for l in ts ts_c8192 ts_c1024; do echo "$l $(grep -E '^GM-(MASE|CRPS)' "$E/results_box/score_${RUN}_r2_130k_${l}_756450d0.txt" 2> /dev/null | sed -E 's/.*: //' | paste -sd/)"; done | paste -sd';')
ev "STOP COMPLETE $RUN 130k: GM-MASE/GM-CRPS $sc (the head on cf-513bm, the scores on elisa)"
log "end"
