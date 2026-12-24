#!/bin/bash
# The trainer of a run of cf#513 goes on from its <k> save, and a head box (head_box_start.sh) trains its heads. It ends
# the pause method of the trainer box (pause_loop.sh, follow_heads.sh, the running head, score_loop.sh: each by PID, after
# a check of its command), moves the files of a partial head to heads/partial_<k>k/, then starts stop_loop.sh of the run
# folder with STOPS and WAIT_AT. It refuses when a trainer or a score runs, or when the newest save is not the <k> save.
#   BOX=root@<ip> PORT=<port> RUN=<run> STOPS="50 75 160 240 320" WAIT_AT="75" bash trainer_alone.sh <k>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; STOPS="${STOPS:?}"; WAIT_AT="${WAIT_AT:-}"
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513
LOOP=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box/run_folder/stop_loop.sh
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
scp -q $O -P "$PORT" "$LOOP" "$BOX:$H/$RUN/stop_loop.sh" || { echo "ABORT: no copy of stop_loop.sh"; exit 2; }
cp -p "$LOOP" "$CF/box_train/$RUN/stop_loop.sh"
timeout 300 ssh -p "$PORT" $O "$BOX" "STOPS='$STOPS' WAIT_AT='$WAIT_AT' bash -s $RUN $K" <<'BOX_SIDE'
set -uo pipefail
RUN="$1"; K="$2"; R=/workspace/cf513/$RUN; cd "$R" || exit 2
say() { echo "$(date -u +%FT%TZ) trainer_alone: $*" | tee -a logs/pause_loop.log; }
pgrep -f "python3 .*/[t]rain[.]py .*--run-name $RUN( |\$)" > /dev/null && { echo "ABORT: a trainer runs"; exit 2; }
pgrep -f 'python3 .*/[s]core[.]py ' > /dev/null && { echo "ABORT: a score runs"; exit 2; }
newest=$(ls checkpoints/ | grep -E "^${RUN}(_r[0-9]+)?_[0-9]+k_optimizer[.]pth\$" | sed -E 's/.*_([0-9]+)k_optimizer.pth/\1/' | sort -n | tail -1)
[ "$newest" = "$K" ] || { echo "ABORT: the newest save is ${newest}k, not ${K}k"; exit 2; }
for what in '^bash ([^ ]*/)?pause_loop[.]sh' '^bash ([^ ]*/)?follow_heads[.]sh' 'python3 .*/[t]rain_head[.]py ' \
            '^bash ([^ ]*/)?(score_loop|stop_at|supervise)[.]sh'; do
  for p in $(pgrep -f "$what"); do
    a=$(ps -o args= -p "$p" | cut -c1-90); [ -n "$a" ] || continue
    kill "$p" && say "stopped by PID $p: $a"; sleep 1
  done
done
for i in $(seq 1 30); do pgrep -f 'python3 .*/[t]rain_head[.]py ' > /dev/null || break; sleep 1; done
if [ ! -s "heads/${K}k.done" ] && ls heads/checkpoints/*_"${K}"k_resblock*_losses.csv > /dev/null 2>&1; then
  grep -E '^\[' "logs/head_${K}k.log" | tail -n 1
  mkdir -p "heads/partial_${K}k" && mv heads/checkpoints/*_"${K}"k_resblock* "logs/head_${K}k.log" "heads/partial_${K}k/" && say "the partial head of ${K}k is in heads/partial_${K}k/"
fi
setsid -f nohup bash stop_loop.sh >> logs/pause_loop.log 2>&1 < /dev/null
sleep 75; tail -n 3 logs/pause_loop.log; tail -n 1 logs/supervise.log; tail -n 1 logs/stop_at.log; tail -n 2 logs/train.log | cut -c1-200
ps -eo pid,etimes,args | grep -E '^ *[0-9]+ +[0-9]+ (bash |python3 )' | grep -E 'supervise|stop_|train[.]py|pause_loop|head' | cut -c1-120
ls -la heads heads/partial_*; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
BOX_SIDE
