#!/bin/bash
# cf#528 L_align 1: a test of jobs5.py on elisa with 2 fake run folders (fake trainer, heads and scores; no GPU job).
# The fake trainer writes the save pairs of 10k, 20k, 40k and 80k (every DT s), a head takes 8 s, a score 3 s.
#   bash make_fake.sh <test folder>
set -euo pipefail
T=${1:?}; rm -rf "$T"; mkdir -p "$T/q"
cp ../jobs5.py "$T/q/"
for spec in "3sphere1 2" "3clean1 3"; do
  set -- $spec; tag=$1; dt=$2; D=$T/$tag; mkdir -p "$D/checkpoints" "$D/logs"
  printf 'RUN=run_%s\n' "$tag" > "$D/run.env"; printf 'SCORE_CODE=/x/code_aaaa%s\n' "$dt$dt$dt$dt" > "$D/score.env"
  cat > "$D/supervise.sh" <<EOS
#!/bin/bash
echo "\$(date -u +%FT%TZ) supervise: start 1 of 20: a new run"
echo "step,loss" > checkpoints/run_${tag}_losses.csv
for k in 10 20 40 80; do sleep $dt; echo "\$k,1.0" >> checkpoints/run_${tag}_losses.csv; touch checkpoints/run_${tag}_\${k}k.pth checkpoints/run_${tag}_\${k}k_optimizer.pth; done
echo "\$(date -u +%FT%TZ) supervise: the trainer ended with code 0"
EOS
  printf '#!/bin/bash\nsleep 1\n' > "$D/stop_at.sh"; cp "$D/stop_at.sh" "$D/oom_guard.sh"
  cat > "$D/follow_heads.sh" <<'EOS'
#!/bin/bash
sleep 8; mkdir -p heads; echo "[ 15000] head end" > logs/head_${STOPS}k.log; date > heads/${STOPS}k.done
EOS
  cat > "$D/score_one.sh" <<'EOS'
#!/bin/bash
sha=$(sed -n 's#^SCORE_CODE=.*/code_##p' score.env | cut -c1-8)
sleep 3; d=eval/$1k/$2_$sha; mkdir -p $d/gift_eval_results; printf 'GM-MASE (97 configs): 1.0\nGM-CRPS (97 configs): 0.7\n' > $d/gift_eval_results/summary.txt; echo ok > $d/end
EOS
  printf 'import sys\nprint(" ".join(p + ":none" for p in sys.argv[1:]))\n' > "$D/net_peers.py"
done
cat > "$T/q/jobs5.json" <<EOJ
{"gpus": [4, 5, 0, 1, 2, 3], "slot_gpu": {"4": 2, "5": 3}, "score_slots": [4, 5],
 "runs": [
  {"tag": "3sphere1", "dir": "$T/3sphere1", "stops": [10, 20, 40, 80], "trainer_gpu": 0},
  {"tag": "3clean1", "dir": "$T/3clean1", "stops": [10, 20, 40, 80], "trainer_gpu": 1}
 ]}
EOJ
echo "made $T"
