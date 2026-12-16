#!/bin/bash
# The head and the 2 B4 scores of the 160k stop of the contrastive run on synthetic rows
# (timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth) on elisa, GPU 1 (the order of the orchestrator of
# 2026-12-15 about 04:40 UTC: not on cf-513v, for the credit). The recipe of the earlier stops of this run (resblock,
# classic cosine, 30,000 steps, no --covariates, the Hub stream with head_lookahead.py 4), with the head speed code
# 04a7ce72 (head and scores) and the system python3 of elisa (torch 2.8.0). Nice 19. In order:
#   1. the 160k backbone from S3 to $CF/cs160_head/checkpoints/ (md5 = its ETag);
#   2. the head (heads/checkpoints/<save>_resblock_final.pth), its final to S3 (a new key only);
#   3. the 2 scores into $CF/<run>/eval/160k/b4_04a7ce72/ and b4_c1024_04a7ce72/, and results_box/score_*.txt.
# It prints one line for each step. The Tonk booking of GPU 1 is the job of the runner (before and after).
#   setsid -f nohup bash cs160_head_elisa.sh >> $CF/cs160_head/logs/cs160_head.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; RUN=timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth
D=$CF/cs160_head; CODE=$CF/code_04a7ce72; SHA=04a7ce72; PY=python3; BPY=/home/jupyter/rnd/.venv/bin/python3
NAME=${RUN}_r5_160k; SAVE=$D/checkpoints/$NAME.pth; L=$CF/$RUN
GPU="${GPU:-1}"; GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
log() { echo "$(date -u +%FT%TZ) cs160: $*"; }
mkdir -p "$D/checkpoints" "$D/heads" "$D/logs" "$L/results_box"
# 1. the backbone from S3, md5 = ETag
if [ ! -s "$SAVE" ]; then
  "$BPY" - "$RUN" "$NAME" "$SAVE" <<'PYTHON' || { log "ABORT: no backbone from S3"; exit 2; }
import hashlib, os, sys
import boto3
run, name, path = sys.argv[1:]
s3 = boto3.client("s3", region_name="us-west-2")
key = f"manual/cf_runs/cf-513/{run}/ckpt/{name}.pth"
etag = s3.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
s3.download_file("model.artifacts", key, path + ".part")
md5 = hashlib.md5(open(path + ".part", "rb").read()).hexdigest()
if md5 != etag:
    os.remove(path + ".part"); sys.exit(f"md5 {md5} is not the ETag {etag}")
os.rename(path + ".part", path)
print(f"{name}.pth: md5 {md5} = the S3 ETag")
PYTHON
fi
log "the backbone: $(md5sum "$SAVE" | cut -c1-32)"
# 2. the head
FINAL=$D/heads/checkpoints/${NAME}_resblock_final.pth
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
HF_TOKEN=$(cat /home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
for t in 1 2 3; do
  [ -s "$FINAL" ] && break
  log "head: try $t: train_head.py --backbone $SAVE --head resblock (code $SHA, head_lookahead 4, GPU $GPU, nice 19)"
  (cd "$D/heads" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 HEAD_LOOKAHEAD=4 \
    nice -n 19 "$PY" "$CF/box_train/$RUN/head_lookahead.py" "$CODE/train_head.py" --backbone "$SAVE" --head resblock \
    >> "$D/logs/head_160k.log" 2>&1)
  log "head: try $t: exit code $?"
done
[ -s "$FINAL" ] || { log "HEAD FAILED after 3 tries"; exit 2; }
log "head done: $(md5sum "$FINAL" | cut -c1-32) $FINAL"
"$BPY" - "$RUN" "$FINAL" "$L/s3_box_record.tsv" <<'PYTHON'
import hashlib, os, sys, time
import boto3
run, path, record = sys.argv[1:]
s3 = boto3.client("s3", region_name="us-west-2")
key = f"manual/cf_runs/cf-513/{run}/heads/{os.path.basename(path)}"
md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
try:
    etag = s3.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
    print(f"S3 holds {key} with ETag {etag}: {'= the file' if etag == md5 else 'OTHER BYTES: no copy'}")
except s3.exceptions.ClientError:
    with open(path, "rb") as f:
        s3.put_object(Bucket="model.artifacts", Key=key, Body=f)   # one part: the ETag is the md5
    etag = s3.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
    print(f"{key}: in S3, ETag {etag} {'= the file' if etag == md5 else 'IS NOT THE md5 ' + md5}")
    with open(record, "a") as f:
        f.write(f"{time.strftime('%F %T')}\t{key}\n")
PYTHON
# 3. the 2 scores
for c in full 1024; do
  label=b4; [ "$c" = full ] || label=b4_c$c
  out=$L/eval/160k/${label}_$SHA; mkdir -p "$out"
  for t in 1 2 3; do
    [ -s "$out/gift_eval_results/summary.txt" ] && break
    flags=""; [ "$c" = full ] || flags="--context $c"; [ "$t" -gt 1 ] && flags="$flags --resume"
    log "score $label: try $t: score.py --backbone $SAVE --head $FINAL $flags (code $SHA, GPU $GPU)"
    (cd "$out" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GIFT_EVAL=$GIFT_EVAL \
      nice -n 19 "$PY" "$CODE/score.py" --backbone "$SAVE" --head "$FINAL" $flags --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
  done
  if [ -s "$out/gift_eval_results/summary.txt" ]; then
    { echo "backbone $SAVE"; echo "head $FINAL"; echo "score code $CODE, decode b4, context $c, torch $("$PY" -c 'import torch; print(torch.__version__)')"
      grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } > "$L/results_box/score_${NAME}_${label}_$SHA.txt"
    log "SCORE 160k $label $SHA: $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
  else
    log "score $label: SCORE FAILED after 3 tries"
  fi
done
log "end"
