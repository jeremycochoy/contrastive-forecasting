#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_C_brief.md): run C starts on GPU 0 of cf-513an as soon as that GPU is free (the head B 40k ends;
# jobs_an.sh of cf-513an then gives GPU 0 no new job: run C holds it). Free: no compute process and less than 1,000 MiB in use,
# at 2 checks 30 s apart. Then start_an.sh <run C> 0.
#   setsid -f nohup bash start_c_when_free.sh >> logs/start_c_when_free.log 2>&1 < /dev/null
set -uo pipefail
W=/home/jupyter/cf_runs/cf-513/w32k_p16; L=$W/logs; RC=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@154.7.90.1; P=46047; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) start_c_when_free: $*"; }
free() { local u; u=$(timeout 60 ssh -n $O -p $P $B "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' '); [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ]; }
log "wait for a free GPU 0 on cf-513an (the head B 40k runs there)"
until free && sleep 30 && free; do sleep 30; done
log "GPU 0 is free: start_an.sh $RC 0"
cd "$W" && bash start_an.sh "$RC" 0 >> "$L/start_$RC.log" 2>&1
log "start_an.sh: $(tail -n 1 "$L/start_$RC.log" | cut -c1-200)"
