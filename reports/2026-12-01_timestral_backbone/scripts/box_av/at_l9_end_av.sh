#!/bin/bash
# cf#513, 2026-12-23 (16:5x UTC: each Hub account holds about one job today): at the end of the [L9] trainer on cf-513be (130k,
# supervise.log "stop file, end"), token 2 is free. Then the [F+Lrep] 40k head on cf-513bc, paused since 16:41 UTC (SIGSTOP, it read with
# the agent token of the GRU), starts again from step 0 with token 2: the bc dispatcher stops (PID), the paused head stops (PID), its
# files go aside, its claims go, run.env of cf-513bc names token 2, the dispatcher starts again (it starts the head). Blue seed 3 stays on
# the anonymous stream (the lowest priority).
#   setsid -f nohup bash at_l9_end_av.sh >> logs/at_l9_end_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
BE="-p 33917 root@204.244.133.155"; BC="-p 41568 root@31.13.216.156"
log() { echo "$(date -u +%FT%TZ) at_l9_end: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for the end of [L9] on cf-513be"
until [ "$(timeout 60 ssh -n $O $BE "grep -c 'stop file, end' /workspace/cf513/$L9/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 120; done
log "[L9] ended: $(timeout 60 ssh -n $O $BE "tail -n 2 /workspace/cf513/$L9/logs/supervise.log | paste -sd'|'")"
old=$(for p in $(pgrep -f 'jobs_box2.sh'); do tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513bc$' && [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] && echo "$p"; done)
[ -n "$old" ] && kill $old && log "the bc dispatcher stopped (PID $old)"
for p in $(pgrep -f 'pull_head_v4.sh'); do e=$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null); grep -q "^RUN=$R1$" <<< "$e" && grep -q '^LABEL=cf-513bc$' <<< "$e" && kill "$p" && log "the head puller stopped (PID $p)"; done
timeout 120 ssh -n $O $BC "for p in \$(pgrep -f '[f]ollow_heads.sh'); do kill \$p; done; sleep 1
for p in \$(pgrep -f 'python3 .*[h]ead_lookahead[.]py .*$R1'); do kill -KILL \$p; done; sleep 3; for p in \$(pgrep -f '[h]ead_sampler.sh'); do kill \$p; done
R=/workspace/cf513/$R1; A=\$R/heads/aside_40k_paused; mkdir -p \$A; mv \$R/heads/checkpoints/${R1}_r2_40k_resblock* \$A/ 2> /dev/null
for f in head_40k.log head40_rows.tsv head40_gpu.csv; do [ -e \$R/logs/\$f ] && mv \$R/logs/\$f \$A/; done; true"
F=$CF/box_train/$R1/run.env.bc
python3 - "$F" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s, n = re.subn(r'^HF_TOKEN_FILE=.*$', '# the end of [L9] (at_l9_end_av.sh): token 2 alone for this head.\nHF_TOKEN_FILE=/root/.cf513_hf_token2', s, count=1, flags=re.M)
assert n == 1
open(p, "w").write(s)
PY
scp -q -P 41568 $O "$F" root@31.13.216.156:/workspace/cf513/$R1/run.env
for d in "$CF/head_claims/${R1}_40k" "$L/claims/head_${R1}_40k"; do rm -f "$d/owner.txt" "$d/box"; rmdir "$d" 2> /dev/null; done
cd "$W" && eval "$(cat "$L/jobs_bc_gru_cmd.txt")"
ev "AT L9 END: the [F+Lrep] 40k head on cf-513bc starts again from step 0 with token 2 (the paused try aside)"
