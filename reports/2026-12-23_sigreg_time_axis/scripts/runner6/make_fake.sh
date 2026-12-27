#!/bin/bash
# cf#528 c144: a test of jobs6.py on elisa with 1 fake run folder (fake trainer, heads and scores; no GPU job), with the slots of
# jobs6.json (slot 0 = GPU 0 for the trainer, slot 1 = GPU 1, score-only slot 2 on GPU 1). make_fake.sh of runner5 for one run.
# The fake trainer writes the save pairs of 10k, 20k, 40k, 60k and 80k (every 2 s), a head takes 8 s, a score 3 s.
#   bash make_fake.sh <test folder>; then cd <test folder>/q && JOBS_SLEEP=1 JOBS_AGE=0 python3 jobs6.py
set -euo pipefail
T=${1:?}; rm -rf "$T"; mkdir -p "$T/q"
cp ../jobs6.py "$T/q/"
tag=c144; dt=2; D=$T/$tag; mkdir -p "$D/checkpoints" "$D/logs"
printf 'RUN=run_%s\n' "$tag" > "$D/run.env"; printf 'SCORE_CODE=/x/code_33e5df3d\n' > "$D/score.env"
cat > "$D/supervise.sh" <<EOS
#!/bin/bash
echo "\$(date -u +%FT%TZ) supervise: start 1 of 20: a new run"
echo "step,loss" > checkpoints/run_${tag}_losses.csv
for k in 10 20 40 60 80; do sleep $dt; echo "\$k,1.0" >> checkpoints/run_${tag}_losses.csv; touch checkpoints/run_${tag}_\${k}k.pth checkpoints/run_${tag}_\${k}k_optimizer.pth; done
echo "\$(date -u +%FT%TZ) supervise: the trainer ended with code 0"
EOS
printf '#!/bin/bash\nsleep 1\n' > "$D/stop_at.sh"; cp "$D/stop_at.sh" "$D/oom_guard.sh"
cat > "$D/follow_heads.sh" <<'EOS'
#!/bin/bash
echo "$(date -u +%T) head ${STOPS}k start on GPU $CUDA_VISIBLE_DEVICES" >> ../heads_order.log
sleep 8; mkdir -p heads; echo "[ 15000] head end" > logs/head_${STOPS}k.log; date > heads/${STOPS}k.done
EOS
cat > "$D/score_one.sh" <<'EOS'
#!/bin/bash
sha=$(sed -n 's#^SCORE_CODE=.*/code_##p' score.env | cut -c1-8)
echo "$(date -u +%T) score $1k $2 start on GPU $CUDA_VISIBLE_DEVICES" >> ../heads_order.log
sleep 3; d=eval/$1k/$2_$sha; mkdir -p $d/gift_eval_results; printf 'GM-MASE (97 configs): 1.0\nGM-CRPS (97 configs): 0.7\n' > $d/gift_eval_results/summary.txt; echo ok > $d/end
EOS
printf 'import sys\nprint(" ".join(p + ":none" for p in sys.argv[1:]))\n' > "$D/net_peers.py"
cat > "$T/q/jobs6.json" <<EOJ
{"gpus": [2, 0, 1], "slot_gpu": {"2": 1}, "score_slots": [2],
 "runs": [
  {"tag": "c144", "dir": "$T/c144", "stops": [10, 20, 40, 60, 80], "trainer_gpu": 0}
 ]}
EOJ
echo "made $T"
