#!/usr/bin/env bash
# The resblock head of the old and of the new code on the same backbone save (#513, implement brief round 7): <steps>
# steps at <rows> rows of the Hub stream, one run at a time on one GPU. Then the losses of the 2 runs and their steps
# per second.
#     head_pair.sh <old code folder> <new code folder> <backbone .pth> <rows> <steps> <out folder> <GPU>
set -euo pipefail
old=$1 new=$2 backbone=$3 rows=$4 steps=$5 out=$6 gpu=$7
HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$out"
for code in old new; do
    rm -rf "${out:?}/$code"
    ( cd "${!code}" && nice -n 19 python3 train_head.py --backbone "$backbone" --steps "$steps" --batch-size "$rows" \
        --log-every 50 --save-every 1000000 --save-dir "$out/$code" --run-name h > "$out/$code.log" 2>&1 )
    echo "$code: $(grep '^\[' "$out/$code.log" | tail -n 1)"
done
python3 - "$out" <<'EOF'
import csv, statistics, sys
rows = {c: list(csv.DictReader(open(f"{sys.argv[1]}/{c}/h_losses.csv"))) for c in ("old", "new")}
a, b = ([float(r["loss"]) for r in rows[c]] for c in ("old", "new"))
rel = [abs(x - y) / abs(x) for x, y in zip(a, b)]
print(f"{len(a)} steps: the same Hub rows at each step: {[r['hf_rows_consumed'] for r in rows['old']] == [r['hf_rows_consumed'] for r in rows['new']]}")
print(f"loss, relative difference: step 1 {rel[0]:.1e}, median {statistics.median(rel):.1e}, largest {max(rel):.1e}")
print(f"mean loss of the last 50 steps: old {statistics.mean(a[-50:]):.5f}, new {statistics.mean(b[-50:]):.5f}")
EOF
