#!/bin/bash
# cf#528 lambda10: a test of jobs7.py on elisa with 1 fake run folder (fake trainer, heads and scores; no GPU job), with the slots of
# jobs7.json (slot 0 = GPU 0 for the trainer, then the heads and the scores; score-only slot 1 on GPU 0). make_fake.sh of runner6
# for one GPU. The fake trainer writes the save pairs of 10k, 20k, 40k, 60k and 80k (every 2 s), a head takes 8 s, a score 3 s.
# Each job writes its start and its end to heads_order.log. PRE_DONE=1: heads/10k.done exists before the start (as after a resume
# on a new box), thus the guard of jobs7.py must keep the score slot free while the trainer runs.
#   [PRE_DONE=1] bash make_fake.sh <test folder>; then cd <test folder>/q && JOBS_SLEEP=1 JOBS_AGE=0 python3 jobs7.py
set -euo pipefail
T=${1:?}; rm -rf "$T"; mkdir -p "$T/q"
cp "$(dirname "$0")/../jobs7.py" "$T/q/"
tag=lambda10; dt=2; D=$T/$tag; mkdir -p "$D/checkpoints" "$D/logs" "$D/heads"
printf 'RUN=run_%s\n' "$tag" > "$D/run.env"; printf 'SCORE_CODE=/x/code_33e5df3d\n' > "$D/score.env"
cat > "$D/supervise.sh" <<EOS
#!/bin/bash
echo "\$(date -u +%T.%N | cut -c1-12) trainer start on GPU \$CUDA_VISIBLE_DEVICES" >> ../heads_order.log
echo "\$(date -u +%FT%TZ) supervise: start 1 of 20: a new run"
echo "step,loss" > checkpoints/run_${tag}_losses.csv
for k in 10 20 40 60 80; do sleep $dt; echo "\$k,1.0" >> checkpoints/run_${tag}_losses.csv; touch checkpoints/run_${tag}_\${k}k.pth checkpoints/run_${tag}_\${k}k_optimizer.pth; done
sleep 3
echo "\$(date -u +%FT%TZ) supervise: the trainer ended with code 0"
echo "\$(date -u +%T.%N | cut -c1-12) trainer end" >> ../heads_order.log
EOS
printf '#!/bin/bash\nsleep 1\n' > "$D/stop_at.sh"; cp "$D/stop_at.sh" "$D/oom_guard.sh"
cat > "$D/follow_heads.sh" <<'EOS'
#!/bin/bash
echo "$(date -u +%T.%N | cut -c1-12) head ${STOPS}k start on GPU $CUDA_VISIBLE_DEVICES" >> ../heads_order.log
sleep 8; mkdir -p heads; echo "[ 15000] head end" > logs/head_${STOPS}k.log; date > heads/${STOPS}k.done
echo "$(date -u +%T.%N | cut -c1-12) head ${STOPS}k end" >> ../heads_order.log
EOS
cat > "$D/score_one.sh" <<'EOS'
#!/bin/bash
sha=$(sed -n 's#^SCORE_CODE=.*/code_##p' score.env | cut -c1-8)
echo "$(date -u +%T.%N | cut -c1-12) score $1k $2 start on GPU $CUDA_VISIBLE_DEVICES" >> ../heads_order.log
sleep 3; d=eval/$1k/$2_$sha; mkdir -p $d/gift_eval_results; printf 'GM-MASE (97 configs): 1.0\nGM-CRPS (97 configs): 0.7\n' > $d/gift_eval_results/summary.txt; echo ok > $d/end
echo "$(date -u +%T.%N | cut -c1-12) score $1k $2 end" >> ../heads_order.log
EOS
printf 'import sys\nprint(" ".join(p + ":none" for p in sys.argv[1:]))\n' > "$D/net_peers.py"
[ "${PRE_DONE:-0}" = 1 ] && { touch "$D/checkpoints/run_${tag}_10k.pth" "$D/checkpoints/run_${tag}_10k_optimizer.pth"; date > "$D/heads/10k.done"; echo "[ 15000] head end" > "$D/logs/head_10k.log"; }
cat > "$T/q/jobs7.json" <<EOJ
{"gpus": [1, 0], "slot_gpu": {"1": 0}, "score_slots": [1],
 "runs": [
  {"tag": "lambda10", "dir": "$T/lambda10", "stops": [10, 20, 40, 60, 80], "trainer_gpu": 0}
 ]}
EOJ
touch "$D/go"
echo "made $T"
