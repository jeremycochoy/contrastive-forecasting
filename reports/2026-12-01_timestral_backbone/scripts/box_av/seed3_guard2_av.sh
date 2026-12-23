#!/bin/bash
# cf#513, 2026-12-23 (the order of the user of 17:07 UTC through the orchestrator: blue seed 3 reads with token 2 beside the [L9] trainer,
# with a guard; v2, the orchestrator of 19:3x UTC: the guard acts only on refused reads, never on the rate): each 2 min, the last step and the lines with 429 (since its last resume) of the [L9] trainer on cf-513be. If [L9] makes
# under 2.1 steps/s over the last 10 min, or its 429 lines grow by 50 or more in 10 min, blue seed 3 on cf-513bh goes back to the
# anonymous stream (run.env, then a trainer restart from its newest save) until [L9] ends: the event SEED3 GUARD ANON. At the end of
# [L9] (supervise.log "stop file, end"), blue seed 3 reads with token 2 (again if the guard acted): the event SEED3 GUARD END.
#   setsid -f nohup bash seed3_guard2_av.sh >> logs/seed3_guard_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
BE="-p 33917 root@204.244.133.155"; BH="-p 17065 root@70.69.196.44"; F=$CF/box_train/$C3/run.env
log() { echo "$(date -u +%FT%TZ) seed3_guard: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
set_token() {  # anon|token2: run.env of elisa and of cf-513bh, then a restart of the trainer (supervise.sh resumes it)
  local want=/root/.cf513_no_token; [ "$1" = token2 ] && want=/root/.cf513_hf_token2
  python3 - "$F" "$want" "$2" << 'PY'
import re, sys
p, want, why = sys.argv[1:4]; s = open(p).read()
s, n = re.subn(r'^HF_TOKEN_FILE=.*$', f'# seed3_guard_av.sh: {why}\nHF_TOKEN_FILE={want}', s, count=1, flags=re.M)
assert n == 1
open(p, "w").write(s)
PY
  scp -q -P 17065 $O "$F" root@70.69.196.44:/workspace/cf513/$C3/run.env
  timeout 90 ssh -n $O $BH "R=/workspace/cf513/$C3; [ -e \$R/stop ] && exit 3; T=\$(cat \$R/trainer.pid); kill -TERM \$T; sleep 15; [ -e /proc/\$T ] && kill -KILL \$T; true"
}
declare -a T S Q Q3; anon=""
log "start"
while :; do
  st=$(timeout 60 ssh -n $O $BE "R=/workspace/cf513/$L9; C=\$(ls -t \$R/checkpoints/${L9}_r*_losses.csv | head -n 1); s=\$(tail -n 1 \$C | cut -d, -f1); m=\$(grep -n '^resumed ' \$R/logs/train.log | tail -n 1 | cut -d: -f1); echo \"\${s:-0} \$(tail -n +\${m:-1} \$R/logs/train.log | grep -c ' 429') \$(grep -c 'stop file, end' \$R/logs/supervise.log)\"")
  read -r step q ended <<< "$st"; now=$(date +%s)
  if [ "${ended:-0}" -ge 1 ] 2> /dev/null; then
    if [ -n "$anon" ]; then set_token token2 "the end of [L9]: token 2 again"; ev "SEED3 GUARD END: [L9] ended, blue seed 3 back to token 2 (a restart from its newest save)"
    else ev "SEED3 GUARD END: [L9] ended, blue seed 3 keeps token 2"; fi
    exit 0
  fi
  T+=("$now"); S+=("${step:-0}"); Q+=("${q:-0}")
  rate=""; dq=""
  for i in "${!T[@]}"; do [ $(( now - T[i] )) -ge 600 ] && { rate=$(python3 -c "print(f'{(${S[-1]} - ${S[i]}) / ($now - ${T[i]}):.2f}')"); dq=$(( ${Q[-1]} - ${Q[i]} )); }; done
  log "[L9] step ${step:-?}, 429 lines ${q:-?}, over 10 min: rate ${rate:-not yet}, 429 growth ${dq:-not yet}, seed 3: ${anon:+anonymous}${anon:-token 2}"
  q3=$(timeout 60 ssh -n $O $BH "R=/workspace/cf513/$C3/logs/train.log; m=\$(grep -n '^resumed ' \$R | tail -n 1 | cut -d: -f1); tail -n +\${m:-1} \$R | grep -c ' 429'"); Q3+=("${q3:-0}")
  d3=""; for i in "${!T[@]}"; do [ $(( now - T[i] )) -ge 600 ] && d3=$(( ${Q3[-1]} - ${Q3[i]} )); done
  log "seed 3: 429 lines ${q3:-?} since its last resume, growth over 10 min ${d3:-not yet}"
  if [ -z "$anon" ] && [ -n "$dq" ] && { [ "$dq" -ge 50 ] || [ "${d3:-0}" -ge 50 ]; }; then
    set_token anon "the guard: $dq more lines with 429 for [L9], ${d3:-?} for seed 3, in 10 min" && anon=1 && \
      ev "SEED3 GUARD ANON: $dq more lines with 429 for [L9] and ${d3:-?} for seed 3 in 10 min ([L9] at $rate steps/s): blue seed 3 back to the anonymous stream until the [L9] end"
  fi
  sleep 120
done
