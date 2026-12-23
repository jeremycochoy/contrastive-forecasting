#!/bin/bash
# cf#513, 2026-12-23 (the 2 jobs of the user for the "Forecast heads" appendix, via the orchestrator, about 00:2x UTC): the elisa side of
# one new head on the frozen 80k save of [E+Lrep] (variant resblock30k: --head resblock --steps 30000; variant linear15k: --head linear
# --steps 15000; both --schedule linear and the HEAD_FLAGS of [E+Lrep]). In order:
#   1. the 80k save pair from S3 to the box (seed_save_to_head_box.py), the md5 of the box save = its S3 ETag;
#   2. special_box.sh on the box (the head in heads_<variant>/, then its score at the context 32,768);
#   3. the params line of the head log, and at 600 rows the rate near step 300 and the peak (head_rate.py): the event SPECIAL START;
#   4. at the end file of the box: the head log, the sampler files, the box log and score.log to $CF/<run>/logs_box_cf-513ax_80k_<variant>/,
#      the eval folder to $CF/<run>/eval_<variant>/, the results file to $CF/<run>/results_box/score_<run>_80k_<variant>_ts_f2c21236.txt,
#      the head final and its optimizer file to s3://model.artifacts/manual/cf_runs/cf-513/<run>/heads_<variant>/ (copy_file: never
#      over an object, the ETag checked; a line in $CF/<run>/s3_box_record.tsv); then logs/special_<variant>.done and the event SPECIAL END.
#   setsid -f nohup bash special_head_ax.sh <resblock30k|linear15k> <GPU> >> logs/special_<variant>.log 2>&1 < /dev/null
set -uo pipefail
V=${1:?}; G=${2:?}
case $V in resblock30k) HT=resblock; ST=30000 ;; linear15k) HT=linear; ST=15000 ;; *) echo "unknown variant $V"; exit 2 ;; esac
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ax; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=root@76.71.90.228; P=30302; LABEL=cf-513ax
RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; R=$H/$RUN; NAME=${RUN}_80k_$V
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
XS="ssh -p $P $O"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) special_head $V: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
done_file() { echo "$1" > "$L/special_$V.done"; }
fail() { log "FAIL: $*"; ev "SPECIAL FAILED $V on $LABEL GPU $G: $*"; done_file "failed: $*"; exit 2; }
rm -f "$L/special_$V.done"
log "start on GPU $G: --head $HT --steps $ST"
# 1. the save pair
xb "mkdir -p $R/checkpoints $R/logs" || fail "no ssh"
if ! xb "[ -s $R/checkpoints/${RUN}_80k_optimizer.pth ] && [ -s $R/checkpoints/${RUN}_80k.pth ]"; then
  T=1900 timeout 1800 "$PY" "$CF/runner/seed_save_to_head_box.py" "$RUN" "$B" "$P" 80 >> "$L/seed_${LABEL}.log" 2>&1 || fail "the seed of the 80k pair from S3"
fi
m=$(T=300 xb "md5sum $R/checkpoints/${RUN}_80k.pth" | cut -c1-32)
e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$RUN/ckpt/${RUN}_80k.pth" 2> /dev/null)
[ -n "$m" ] && [ "$m" = "$e" ] || fail "the md5 of the box save '$m' is not its S3 ETag '$e'"
log "${RUN}_80k.pth md5 $m = its S3 ETag"
# 2. the head and its score on the box
scp -q -P "$P" $O "$W/special_box.sh" "$B:$R/special_box.sh" && scp -q -P "$P" $O "$W/head_sampler.sh" "$B:$H/head_sampler.sh" || fail "no copy of special_box.sh"
xb "[ -e $R/special_$V.end ] && rm -f $R/special_$V.end; cd $R && setsid -f nohup bash special_box.sh $V $HT $ST $G >> logs/special_$V.log 2>&1 < /dev/null" || fail "no start on the box"
# 3. the params line, the rate and the peak
params=""; for i in $(seq 1 40); do
  params=$(xb "grep -m 1 ' head, .* parameters, ' $R/logs/head_80k_$V.log 2> /dev/null"); [ -n "$params" ] && break
  xb "[ -s $R/special_$V.end ]" && break; sleep 15
done
log "params: ${params:-none}"
end=$(( $(date +%s) + 3600 ))
until [ "$(xb "tail -n 1 $R/logs/head80_${V}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do
  xb "[ -s $R/special_$V.end ]" && break
  [ "$(date +%s)" -lt "$end" ] || { ev "SPECIAL PROBLEM $V on GPU $G: fewer than 600 rows after 60 min"; break; }
  sleep 30
done
mkdir -p "$L/special_$V"
scp -q -P "$P" $O "$B:$R/logs/head80_${V}_rows.tsv" "$B:$R/logs/head80_${V}_gpu.csv" "$L/special_$V/" 2> /dev/null
rate=$(python3 "$W/head_rate.py" "$L/special_$V/head80_${V}_rows.tsv" "$L/special_$V/head80_${V}_gpu.csv" 2>&1 | paste -sd';')
ev "SPECIAL START $V on $LABEL GPU $G: ${params:-no params line}; $rate"
# 4. the end
end=$(( $(date +%s) + 8 * 3600 ))
until [ -n "$(xb "cat $R/special_$V.end 2> /dev/null")" ]; do
  [ "$(date +%s)" -lt "$end" ] || fail "no end file after 8 h"
  sleep 120
done
st=$(xb "cat $R/special_$V.end")
D=$CF/$RUN/logs_box_${LABEL}_80k_$V; mkdir -p "$D" "$CF/$RUN/eval_$V" "$CF/$RUN/results_box"
timeout 600 rsync -a -e "$XS" "$B:$R/logs/head_80k_$V.log" "$B:$R/logs/head80_${V}_rows.tsv" "$B:$R/logs/head80_${V}_gpu.csv" "$B:$R/logs/special_$V.log" \
  "$B:$R/logs/head_sampler_$V.log" "$D/" < /dev/null || log "the pull of the logs failed"
timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' -e "$XS" \
  "$B:$R/eval_$V/" "$CF/$RUN/eval_$V/" < /dev/null || log "the pull of the eval folder failed"
[ "$st" = ok ] || fail "the box: $st ($(tail -n 3 "$D/special_$V.log" 2> /dev/null | paste -sd'|' | cut -c1-200))"
scp -q -P "$P" $O "$B:$R/results/score_${RUN}_80k_${V}_ts_f2c21236.txt" "$CF/$RUN/results_box/" || fail "no copy of the results file"
rows=$(wc -l < "$CF/$RUN/eval_$V/ts_f2c21236/gift_eval_results/all_results.csv" 2> /dev/null)
[ "$rows" = 98 ] || fail "the results file on elisa has ${rows:-no} lines, not 98"
timeout 1800 "$PY" - "$RUN" "$B" "$P" "$R/heads_$V/checkpoints" "$NAME" "$V" "$CF/$RUN/s3_box_record.tsv" <<'PYTHON' > "$L/special_${V}_s3.txt" 2>&1 || fail "the S3 copy of the head final ($(tail -n 2 "$L/special_${V}_s3.txt" | paste -sd'|'))"
import sys
import time
run, target, port, folder, name, variant, record = sys.argv[1:]
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)
done = S.recorded(record) if __import__("os").path.exists(record) else set()
for f in (f"{name}_final.pth", f"{name}_final_optimizer.pth"):
    if f not in box.run(f"ls {folder}").stdout.split():
        print(f"no {f} on the box")
        continue
    key = f"manual/cf_runs/cf-513/{run}/heads_{variant}/{f}"
    if key in done or S.copy_file(box, client, key, f"{folder}/{f}", print):
        if key not in done:
            with open(record, "a") as out:
                out.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")
        print(f"S3 s3://model.artifacts/{key}")
    else:
        raise SystemExit(f"no S3 copy of {f}")
PYTHON
keys=$(grep '^S3 ' "$L/special_${V}_s3.txt" | cut -d' ' -f2 | paste -sd' ')
grep -q "_final.pth$" <<< "$(tr ' ' '\n' <<< "$keys")" || fail "no head final in S3"
sc=$(grep -E '^GM-' "$CF/$RUN/results_box/score_${RUN}_80k_${V}_ts_f2c21236.txt" | awk '{print $NF}' | paste -sd/)
done_file "ok $sc"
ev "SPECIAL END $V on $LABEL GPU $G: GM-MASE/GM-CRPS $sc at 32,768; score $CF/$RUN/results_box/score_${RUN}_80k_${V}_ts_f2c21236.txt; S3 $keys; ${params:-no params line}"
log "end"
