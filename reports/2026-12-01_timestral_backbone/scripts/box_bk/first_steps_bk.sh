#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the first steps of cf-513bk as those of cf-513bg (runner/first_steps_box_v2.sh,
# then the second token as token2_cf-513bg.log). In order: the SSH key of elisa (key_heal.sh), the first check (GPU, CPU quota, RAM,
# disk, torch, gcc), the token of the agent account in /root/.cf513_hf_token and the token of the account of experiments/hf_token.txt
# in /root/.cf513_hf_token2 (the token of [L9], HF_TOKEN_FILE of run.env), each root only (mode 600), never printed, md5 checked;
# then the Hub speed gate with the first token (hub_rate.sh, gate 80 MB/s: a measure, the trainer reads the Hub stream).
#   setsid -f nohup bash first_steps_bk.sh >> logs/first_steps_bk.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs
B=root@122.117.118.68; P=39007; LABEL=cf-513bk; ID=67822973
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
T1=/home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt; T2=/home/jupyter/contrastive-forecasting/experiments/hf_token.txt
BOX=$B PORT=$P LABEL=$LABEL ID=$ID TOKEN=$T1 CODE=$CF/code_756450d0 LOGS=$L MIN=80 bash $CF/runner/first_steps_box_v2.sh
[ -s "$T2" ] || { echo "ABORT: no second token file"; exit 2; }
timeout 60 ssh -p $P $O $B 'umask 077; cat > /root/.cf513_hf_token2.tmp && chmod 600 /root/.cf513_hf_token2.tmp && mv /root/.cf513_hf_token2.tmp /root/.cf513_hf_token2' < "$T2"
a=$(md5sum < "$T2" | cut -c1-32); b=$(timeout 60 ssh -n -p $P $O $B 'md5sum < /root/.cf513_hf_token2 | cut -c1-32; stat -c "%a %U" /root/.cf513_hf_token2' | paste -sd' ')
[ "$a" = "${b%% *}" ] && same=yes || same=NO
echo "$(date -u +%FT%TZ) $LABEL: the second Hub token (the account of experiments/hf_token.txt, the token of [L9]) is in /root/.cf513_hf_token2 (mode/owner: ${b#* }): same as the elisa file: $same" | tee $L/token2_$LABEL.log
echo "$(date -u +%FT%TZ) first_steps_bk: end"
