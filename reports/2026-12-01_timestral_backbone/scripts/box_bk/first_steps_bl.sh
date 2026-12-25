#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC): the first steps of the head box cf-513bl (first_steps_bk.sh with one
# token): the SSH key of elisa, the first check (GPU, CPU quota, RAM, disk, torch, gcc), the token of the agent account (token 1, the other
# account than the trainer of cf-513bk) in /root/.cf513_hf_token (mode 600, never printed, md5 checked), the Hub speed gate (hub_rate.sh).
#   setsid -f nohup bash first_steps_bl.sh >> logs/first_steps_bl.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs
B=root@131.226.219.15; P=40087; LABEL=cf-513bl; ID=67838566
T1=/home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt
BOX=$B PORT=$P LABEL=$LABEL ID=$ID TOKEN=$T1 CODE=$CF/code_756450d0 LOGS=$L MIN=80 bash $CF/runner/first_steps_box_v2.sh
echo "$(date -u +%FT%TZ) first_steps_bl: end"
