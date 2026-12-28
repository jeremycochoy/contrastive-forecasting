#!/bin/bash
# cf#528 lambda100: a test of jobs8.py on elisa with 1 fake run folder (fake trainer, head and scores; no GPU job), with the slots
# of jobs8.json (slot 0 = GPU 0 for the trainer, then the head and a score; score-only slots 1 and 2 on GPU 0). make_fake.sh of
# runner7 for the stop 80 only. The fake trainer writes the save pairs of 10k, 20k, 40k, 60k and 80k (every 2 s), the head takes
# 8 s, a score 3 s. Each job writes its start and its end to heads_order.log.
#   LIMIT=<USD>: the limit of the cost guard (5.5: the head starts; 0: NO MORE HEADS and the file HOLD).
#   bash make_fake8.sh <test folder>; then cd <test folder>/q && JOBS_SLEEP=1 JOBS_AGE=0 python3 jobs8.py
set -euo pipefail
T=${1:?}; rm -rf "$T"; mkdir -p "$T/q"
cp "$(dirname "$0")/../jobs8.py" "$T/q/"
tag=lambda100; dt=2; D=$T/$tag; mkdir -p "$D/checkpoints" "$D/logs" "$D/heads"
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
NOW=$(date -u +%FT%TZ)
cat > "$T/q/jobs8.json" <<EOJ
{"gpus": [2, 1, 0], "slot_gpu": {"1": 0, "2": 0}, "score_slots": [1, 2], "head_order": [80], "score_gate": true,
 "guard": {"extra_usd": 0.0, "rent_utc": "$NOW", "prices": [["$NOW", 0.9519]], "limit_usd": ${LIMIT:-5.5}, "end_h": 0.15,
           "first_head_rate": 3.78, "head_steps": 15000, "head_start_h": 0.05, "scores_h": 0.25},
 "runs": [{"tag": "lambda100", "dir": "$T/lambda100", "stops": [80], "trainer_gpu": 0}]}
EOJ
touch "$D/go"
echo "made $T"
