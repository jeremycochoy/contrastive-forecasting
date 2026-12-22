#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): first_steps_box_v2.sh of runner/ for cf-513ba, with no Hub speed gate.
# The data of cf-513ba comes from cf-513ax over the local network; cf-513ax (its Hub copy) and cf-513aw (2 Hub trainers)
# use the same Hub account now, so this box makes no Hub read before the end of the copy of cf-513ax.
# Steps: the SSH key of elisa (key_heal.sh), the first check (GPU, CPU quota, RAM, disk, torch, gcc), the Hub token of
# the other account in a root-only file (mode 600, never printed, md5 checked).
#   setsid -f nohup bash first_steps_ba.sh >> logs/first_steps_ba.log 2>&1 < /dev/null
BOX=root@76.71.90.228; PORT=33045; LABEL=cf-513ba; ID=67321925; TOKEN=/home/jupyter/contrastive-forecasting/experiments/hf_token.txt
LOGS=/home/jupyter/cf_runs/cf-513/runner/box_ba/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
LOG=$LOGS/ssh_key_$LABEL.log BOX=$BOX PORT=$PORT bash /home/jupyter/cf_runs/cf-513/runner/key_heal.sh || { echo "ABORT: no ssh to $LABEL"; exit 2; }
echo "$(date -u +%FT%TZ) box: $(timeout 120 ssh -n -p $PORT $O $BOX 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"; echo "nproc $(nproc)"; free -g | awk "/Mem:/{print \$2\" GB RAM\"}"; df -BG /workspace | tail -n 1 | awk "{print \"disk \"\$2\" total, \"\$4\" free\"}"; python3 -c "import torch; print(\"torch\", torch.__version__, torch.cuda.is_available())"; echo "gcc $(command -v gcc || echo none)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader' 2>&1 | paste -sd';')" | tee $LOGS/first_ssh_$LABEL.log
[ -s "$TOKEN" ] || { echo "ABORT: no token file"; exit 2; }
timeout 60 ssh -p $PORT $O $BOX 'umask 077; cat > /root/.cf513_hf_token.tmp && chmod 600 /root/.cf513_hf_token.tmp && mv /root/.cf513_hf_token.tmp /root/.cf513_hf_token' < "$TOKEN"
a=$(md5sum < "$TOKEN" | cut -c1-32); b=$(timeout 60 ssh -n -p $PORT $O $BOX 'md5sum < /root/.cf513_hf_token | cut -c1-32; stat -c "%a %U" /root/.cf513_hf_token' | paste -sd' ')
[ "$a" = "${b%% *}" ] && same=yes || same=NO
echo "$(date -u +%FT%TZ) $LABEL (instance $ID): the Hub token is in /root/.cf513_hf_token (mode/owner: ${b#* }): same as $TOKEN: $same" | tee $LOGS/token_$LABEL.log
echo "$(date -u +%FT%TZ) first_steps_ba: end"
