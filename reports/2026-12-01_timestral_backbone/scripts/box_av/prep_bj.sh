#!/bin/bash
# cf#513, 2026-12-23: the run folders of cf-513bj for the GRU 80k head (row 6) and the [F+Lrep] 40k head (the order of the
# orchestrator of about 20:24 UTC). It runs while the copy runs. In order:
#   1. the codes 3f352926 (row 6) and 1bf9dba2 ([F+Lrep]) with copy_code_tar_av.sh (the md5 of the tree: MATCH);
#   2. the run folders /workspace/cf513/<run>: run.env, score.env, score_one.sh, follow_heads.sh and head_lookahead.py of
#      box_train/<run> on elisa (the md5 checked), and head_sampler.sh in /workspace/cf513. HEAD_FLAGS of run.env read the
#      local copy (--data-root /workspace/gift, no HEAD_LOOKAHEAD);
#   3. the save pairs from S3 (seed_save_to_head_box.py: row 6 80k, [F+Lrep] 40k, each ETag checked).
# The last line is "prep_bj: end" or a FAIL line.
#   setsid -f nohup bash prep_bj.sh >> logs/prep_bj.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=root@76.100.228.184; P=23352; LABEL=cf-513bj
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
FILES="run.env score.env score_one.sh follow_heads.sh head_lookahead.py"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) prep_bj: $*"; }
fail() { log "FAIL: $*"; echo "$(date -u +%FT%TZ) BJ PREP FAIL: $*" >> "$L/events.log"; exit 2; }
log "start"
for sha in 3f352926 1bf9dba2; do
  BOX=$B PORT=$P SHA8=$sha timeout 1800 bash "$W/copy_code_tar_av.sh" >> "$L/code_${sha}_$LABEL.log" 2>&1
  tail -n 1 "$L/code_${sha}_$LABEL.log" | grep -q MATCH || fail "no code $sha"
  log "code_$sha: $(tail -n 1 "$L/code_${sha}_$LABEL.log" | cut -c1-120)"
done
scp -q $O -P "$P" "$W/head_sampler.sh" "$B:$H/head_sampler.sh" || fail "no head_sampler.sh"
[ "$(x "md5sum < $H/head_sampler.sh" | cut -c1-32)" = "$(md5sum < "$W/head_sampler.sh" | cut -c1-32)" ] || fail "the md5 of head_sampler.sh"
for run in $A6 $R1; do
  D=$CF/box_train/$run
  x "mkdir -p $H/$run/logs $H/$run/heads $H/$run/checkpoints $H/$run/eval" || fail "no run folder $run"
  for f in $FILES; do scp -q $O -P "$P" "$D/$f" "$B:$H/$run/$f" || fail "no $f of $run"; done
  a=$(cd "$D" && md5sum $FILES | md5sum | cut -c1-32)
  b=$(x "cd $H/$run && md5sum $FILES | md5sum | cut -c1-32")
  [ "$a" = "$b" ] || fail "the md5 of the run folder $run: elisa $a, the box $b"
  log "$run: the run folder (md5 $a = elisa): $(x "cd $H/$run && source run.env > /dev/null 2>&1 && echo \"HEAD_CODE=\$HEAD_CODE; HEAD_FLAGS=\$HEAD_FLAGS; HEAD_LOOKAHEAD=\${HEAD_LOOKAHEAD:-none}\"")"
done
for spec in "$A6 80" "$R1 40"; do
  set -- $spec
  timeout 1800 "$PY" "$CF/runner/seed_save_to_head_box.py" "$1" "$B" "$P" "$2" >> "$L/seed_${LABEL}.log" 2>&1 || fail "the seed of $1 ${2}k (seed_${LABEL}.log)"
  log "$1 ${2}k: $(x "ls -la $H/$1/checkpoints/ | grep -E '_${2}k(_optimizer)?\.pth\$' | awk '{print \$5, \$9}'" | paste -sd' ')"
done
log "end"
