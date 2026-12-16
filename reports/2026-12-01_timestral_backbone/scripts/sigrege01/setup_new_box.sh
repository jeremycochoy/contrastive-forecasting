#!/bin/bash
# The setup of a new box of cf#513 after first_steps_box.sh: gcc, the GIFT-Eval seed (seed_gift_eval.sh) and the code
# folder with 6 rsyncs at one time (the elisa uplink is shared), all at one time. Then setup_box.sh with its md5 checks.
#   BOX=root@<ip> PORT=<port> LABEL=<label> CODE=code_<sha8> RUN=<run> LOGS=<log folder> [CF=<root>] bash setup_new_box.sh
# CF: the folder of box_train/ and of the code folder, for a second box of the same run (cf-513u).
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; LABEL="${LABEL:?}"; CODE="${CODE:?}"; RUN="${RUN:?}"; LOGS="${LOGS:?}"
ROOT=/home/jupyter/cf_runs/cf-513; CF="${CF:-$ROOT}"; T=$ROOT/tools_sigrege01
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
timeout 60 ssh -n -p "$PORT" $O "$BOX" "mkdir -p /workspace/cf513/$CODE"
cd "$CF/$CODE" || exit 2
{ ls -A | grep -v -x -E '\.git|reports'; ls -d reports/* | grep -v -x 'reports/2026-12-01_timestral_backbone'
  ls -d reports/2026-12-01_timestral_backbone/* | grep -v -x 'reports/2026-12-01_timestral_backbone/results'
  ls -d reports/2026-12-01_timestral_backbone/results/*; } > "$LOGS/code_parts_$LABEL.txt"
BOX=$BOX PORT=$PORT CODE=$CODE bash "$ROOT/synth_w8192/parallel_code_copy.sh" "$LOGS/code_parts_$LABEL.txt" \
  >> "$LOGS/parallel_code_copy_$LABEL.log" 2>&1 &
copy=$!
BOX=$BOX BOX_PORT=$PORT timeout 1900 bash "$T/seed_gift_eval.sh" >> "$LOGS/seed_$LABEL.log" 2>&1 &
seed=$!
timeout 600 ssh -n -p "$PORT" $O "$BOX" 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "$(date -u +%FT%TZ) apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "$(date -u +%FT%TZ) apt-get install gcc rc $?"; echo "$(date -u +%FT%TZ) $(gcc --version | head -n 1)"' > "$LOGS/gcc_install_$LABEL.log" 2>&1
wait "$copy" "$seed"
log "gcc, seed and code copy done: $(tail -n 1 "$LOGS/parallel_code_copy_$LABEL.log")"
L=$LOGS/setup_${LABEL}_${RUN}_${CODE#code_}.log
CF=$CF BOX=$BOX BOX_PORT=$PORT CODE=$CODE RUN=$RUN timeout 3000 bash "$T/setup_box.sh" > "$L" 2>&1
log "setup_box.sh rc $?: $(tail -n 1 "$L")"
