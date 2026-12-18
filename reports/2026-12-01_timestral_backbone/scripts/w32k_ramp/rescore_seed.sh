#!/bin/bash
# cf#513, 2026-12-16: the re-score of the 80k stops of the 2 8k EMA-ramp runs with score.py of 8090b8a0 (the Timestral decode),
# the order of the orchestrator of about 21:23 UTC: their existing 80k heads, the contexts 8,192 (the label ts) and 1,024
# (ts_c1024), the results beside the old ones. For each run, in order:
#   1. the 80k save pair from S3 to /workspace/cf513/<run>/checkpoints/ (seed_save_to_head_box.py, each ETag checked);
#   2. the 80k head final and its optimizer file from S3 to /workspace/cf513/<run>/heads/checkpoints/ (get_to_box, each
#      ETag checked: the head puller then finds both in the S3 record and ends);
#   3. the run folder: run.env of box_train/<run>, score.env (SCORE_CODE code_8090b8a0, --decode timestral, the contexts
#      full and 1024), score_one.sh, and heads/80k.done (save and head).
# The dispatcher jobs_am.sh (RESCORE) runs the scores on the GPU that would idle.
# STOPS (default 80): the stops to seed. The order of the orchestrator of about 04:28 UTC on 2026-12-17: the 10k, 20k, 40k
# and 60k stops too (STOPS="10 20 40 60").
#   [STOPS="10 20 40 60"] bash rescore_seed.sh >> logs/rescore_seed.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_ramp; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=root@76.71.90.228; P=41463
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-300}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) rescore_seed: $*"; }
for run in timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k; do
 for K in ${STOPS:-80}; do
  R=$H/$run
  timeout 1800 "$PY" "$CF/runner/seed_save_to_head_box.py" "$run" "$B" "$P" "$K" 2>&1 | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) rescore_seed $run ${K}k: /"
  timeout 1800 "$PY" - "$run" "$B" "$P" "$R/heads/checkpoints" "$K" << 'PYEOF' || { log "FAIL: the head files of $run ${K}k"; exit 2; }
import sys
import time
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
run, target, port, folder, k = sys.argv[1:]
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)
box.run(f"mkdir -p {folder}")
for name in (f"{run}_{k}k_resblock_final.pth", f"{run}_{k}k_resblock_final_optimizer.pth"):
    key = f"manual/cf_runs/cf-513/{run}/heads/{name}"
    held = S.head(client, key)
    if held is None:
        raise SystemExit(f"no object {key}")
    if S.same_on_box(box, f"{folder}/{name}", held):
        print(f"{time.strftime('%FT%TZ', time.gmtime())} rescore_seed {run}: {name} was on the box, ETag = S3", flush=True)
        continue
    S.get_to_box(box, client, key, f"{folder}/{name}", held)
    print(f"{time.strftime('%FT%TZ', time.gmtime())} rescore_seed {run}: {name} on the box, ETag {held[1]} = S3", flush=True)
PYEOF
  cat > "$W/rescore_score.env" << 'EOF'
# cf#513: the re-score of the 80k stop of an 8k EMA-ramp run (the order of the orchestrator of about 21:23 UTC): score.py of
# 8090b8a0 with the Timestral decode (--decode timestral), the contexts 8,192 (full, the label ts) and 1,024 (ts_c1024).
# The results go to eval/80k/<label>_8090b8a0/, beside the old B4 scores (b4_3c5e53e4, b4_c1024_3c5e53e4).
SCORE_CODE=/workspace/cf513/code_8090b8a0
DECODES="timestral"
DECODE_FLAG=1
CONTEXTS="full 1024"
EOF
  # score_one.sh only when the box has none (a copy over a running script breaks it)
  x "[ -s $R/score_one.sh ]" || scp -q $O -P "$P" "$W/box/score_one.sh" "$B:$R/"
  scp -q $O -P "$P" "$CF/box_train/$run/run.env" "$B:$R/" && scp -q $O -P "$P" "$W/rescore_score.env" "$B:$R/score.env" \
    || { log "FAIL: the run folder of $run"; exit 2; }
  save=$(x "ls $R/checkpoints/ | grep -E '^${run}(_r[0-9]+)?_${K}k\.pth\$' | tail -n 1")
  head=$(x "ls $R/heads/checkpoints/ | grep -E '^${run}(_r[0-9]+)?_${K}k_resblock_final\.pth\$' | tail -n 1")
  [ -n "$save" ] && [ -n "$head" ] || { log "FAIL: no save ($save) or no head ($head) of $run ${K}k on the box"; exit 2; }
  x "mkdir -p $R/logs $R/eval $R/results && printf 'save %s\nhead %s\n' $R/checkpoints/$save $R/heads/checkpoints/$head > $R/heads/${K}k.tmp && mv $R/heads/${K}k.tmp $R/heads/${K}k.done && cat $R/heads/${K}k.done" \
    | sed "s/^/$(date -u +%FT%TZ) rescore_seed $run ${K}k: done file: /"
 done
done
log "end"
