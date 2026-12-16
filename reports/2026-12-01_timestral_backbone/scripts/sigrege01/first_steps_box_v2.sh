#!/bin/bash
# The first steps on a new box of cf#513: the SSH key of elisa (key_heal.sh), the first check (GPU, CPU quota, RAM,
# disk, torch, gcc), the Hub token in a root-only file (mode 600, never printed, md5 checked), the Hub speed gate.
# v2 (2026-12-15): the gate MIN of the Hub speed comes from the environment (the order of the orchestrator of 12:29 UTC: 150 MB/s for the new head box).
#   BOX=root@<ip> PORT=<port> LABEL=<label> ID=<vast id> TOKEN=<token file> CODE=<code folder> LOGS=<log folder> \
#     [MIN=<gate in MB/s, 80>] bash first_steps_box_v2.sh
BOX="${BOX:?}"; PORT="${PORT:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"; TOKEN="${TOKEN:?}"; CODE="${CODE:?}"; LOGS="${LOGS:?}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
S=/home/jupyter/cf_runs/cf-513/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/sigrege01
LOG=$LOGS/ssh_key_$LABEL.log BOX=$BOX PORT=$PORT bash /home/jupyter/cf_runs/cf-513/runner/key_heal.sh || { echo "ABORT: no ssh to $LABEL"; exit 2; }
echo "$(date -u +%FT%TZ) box: $(timeout 120 ssh -n -p $PORT $O $BOX 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"; echo "nproc $(nproc)"; free -g | awk "/Mem:/{print \$2\" GB RAM\"}"; df -BG /workspace | tail -n 1 | awk "{print \"disk \"\$2\" total, \"\$4\" free\"}"; python3 -c "import torch; print(\"torch\", torch.__version__, torch.cuda.is_available())"; echo "gcc $(command -v gcc || echo none)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader' 2>&1 | paste -sd';')" | tee $LOGS/first_ssh_$LABEL.log
[ -s "$TOKEN" ] || { echo "ABORT: no token file"; exit 2; }
timeout 60 ssh -p $PORT $O $BOX 'umask 077; cat > /root/.cf513_hf_token.tmp && chmod 600 /root/.cf513_hf_token.tmp && mv /root/.cf513_hf_token.tmp /root/.cf513_hf_token' < "$TOKEN"
a=$(md5sum < "$TOKEN" | cut -c1-32); b=$(timeout 60 ssh -n -p $PORT $O $BOX 'md5sum < /root/.cf513_hf_token | cut -c1-32; stat -c "%a %U" /root/.cf513_hf_token' | paste -sd' ')
[ "$a" = "${b%% *}" ] && same=yes || same=NO
echo "$(date -u +%FT%TZ) $LABEL (instance $ID): the Hub token is in /root/.cf513_hf_token (mode/owner: ${b#* }): same as $TOKEN: $same" | tee $LOGS/token_$LABEL.log
BOX=$BOX BOX_PORT=$PORT INDEX=$CODE/gift_pretrain_index.json.gz MIN=${MIN:-80} timeout 700 bash $S/hub_rate.sh 2>&1 | tee -a $LOGS/hub_rate_$LABEL.log
