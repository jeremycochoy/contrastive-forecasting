#!/usr/bin/env bash
# The saves of the old and of the new code (#513, implement brief round 7). One job at a time on one GPU.
#  1. The new code resumes the save of a running run for 2 steps and saves (<out>/new_save/pair_final.pth).
#  2. The old code resumes that save for 1 step: the saves of the new code keep the format of the old code.
#  3. score.py of the old and of the new code scores the save of the running run and the save of step 1, with the head
#     of the running run, on the configurations of <configs>. compare: the rows of all_results.csv.
#     save_check.sh <old code folder> <new code folder> <save .pth> <head .pth> <configs> <rows> <out folder> <GPU>
set -euo pipefail
old=$1 new=$2 save=$3 head=$4 configs=$5 rows=$6 out=$7 gpu=$8
HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
mkdir -p "$out"
start=$(python3 -c "import torch; print(torch.load('${save%.pth}_optimizer.pth', map_location='cpu', weights_only=False)['step'])")
run() {   # run <code folder> <log> <flags of train.py ...>
    local folder=$1 log=$2
    shift 2
    ( cd "$folder" && nice -n 19 python3 train.py --arch timestral --query-tokens --window 4096 --batch-size "$rows" \
        --save-every 1000000 --save-at "" --log-every 1 "$@" > "$log" 2>&1 )
}
rm -rf "$out/new_save" "$out/old_resume"
run "$new" "$out/new_save.log" --steps $((start + 2)) --resume "$save" --save-dir "$out/new_save" --run-name pair
run "$old" "$out/old_resume.log" --steps $((start + 3)) --resume "$out/new_save/pair_final.pth" \
    --save-dir "$out/old_resume" --run-name pair
echo "new save: $(tail -n 1 "$out/new_save.log")"
echo "old resume of the new save: $(grep resumed "$out/old_resume.log"), $(grep '^\[' "$out/old_resume.log" | tail -n 1)"
for backbone in "$save" "$out/new_save/pair_final.pth"; do
    for code in old new; do
        folder=${!code} dir=$out/score_$(basename "${backbone%.pth}")_$code
        ( cd "$folder" && nice -n 19 python3 score.py --backbone "$backbone" --head "$head" --configs "$configs" \
            --out "$dir" > "$dir.log" 2>&1 )
        echo "$code score.py, $(basename "$backbone"): $(grep 'configurations in' "$dir.log")"
    done
    a=$out/score_$(basename "${backbone%.pth}")_old/all_results.csv b=$out/score_$(basename "${backbone%.pth}")_new/all_results.csv
    if cmp -s "$a" "$b"; then echo "  the same all_results.csv"; else echo "  DIFFERENT all_results.csv"; diff "$a" "$b" || true; fi
done
