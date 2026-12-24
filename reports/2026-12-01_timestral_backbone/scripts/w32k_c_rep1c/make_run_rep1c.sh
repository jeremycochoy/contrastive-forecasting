#!/bin/bash
# cf#513, 2026-12-20 (run_w32k_c_rep1c_elisa_brief.md): the elisa run folder $CF/elisa_train/<run> of run C with L_rep 1.
# run.sh, supervise.sh, stop_at.sh, stop_next_save.sh, follow_heads.sh, head_lookahead.py, train_lookahead.py and
# score_one.sh are those of run C, unchanged. run.env: the FLAGS of run C with "--rep-weight 0" -> "--rep-weight 1
# --rep-positive constant" (the L_rep flags of R32), no "--data-root /workspace/gift" (the stream reads the Hub by HTTP byte
# range), the new --run-name. Elisa paths: CODE and HEAD_CODE $CF/code_e2c14843, GIFT_EVAL of elisa, the Hub token file of
# elisa, GPU 0 only, HEAD_FLAGS of run C with no --data-root, the look-ahead of the Hub stream (4 chunks: the batches stay
# the same), and (from start 2) the expandable segments of the allocator. score.env: SCORE_CODE $CF/code_e2c14843. Then the
# checks of the brief.
#   bash make_run_rep1c.sh > logs/make_run_rep1c.log 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_c_rep1c; CODE8=e2c14843
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
OLD=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
R32=timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
D=$CF/elisa_train/$RUN; S=$CF/box_train/$OLD
[ ! -e "$D" ] || { echo "$D exists"; exit 2; }
flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$S/run.env")
grep -q -- " --rep-weight 0 " <<< "$flags" || { echo "run C has no --rep-weight 0"; exit 2; }
grep -q -- " --data-root /workspace/gift " <<< "$flags" || { echo "run C has no --data-root /workspace/gift"; exit 2; }
flags=${flags/ --rep-weight 0 / --rep-weight 1 --rep-positive constant }
flags=${flags/ --data-root \/workspace\/gift / }
flags="${flags% --run-name *} --run-name $RUN"
grep -q -- "--run-name $RUN\$" <<< "$flags" || { echo "the FLAGS do not end with --run-name $RUN"; exit 2; }
head_flags=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$S/run.env")
grep -q -- "--data-root /workspace/gift " <<< "$head_flags" || { echo "the HEAD_FLAGS of run C have no --data-root"; exit 2; }
head_flags=${head_flags/--data-root \/workspace\/gift /}
mkdir -p "$D/logs" "$D/checkpoints" "$D/heads" "$D/eval" "$D/results"
cp -p "$S"/{run.sh,supervise.sh,stop_at.sh,stop_next_save.sh,follow_heads.sh,head_lookahead.py,train_lookahead.py,score_one.sh} "$D/"
cat > "$D/run.env" <<EOT
# cf#513, 2026-12-20: the orders of the user (19:55:11 UTC): "I think lets go with C. If there is spare compute on elisa, train
# C with L_Rep." (19:56:09 UTC): "once we are done with the L_rep version of C (weight 1, right)" (20:02:27 UTC): "You ar enot
# renting a box. Elisa can hold." The orchestrator: run_w32k_c_rep1c_elisa_brief.md. The FLAGS: those of $OLD (run C), with
# --rep-weight 1 --rep-positive constant (the L_rep flags of R32) in place of --rep-weight 0, and no --data-root: the stream
# reads GiftEvalPretrain from the Hub by HTTP byte range, at the revision of the package index. Code code_$CODE8 (train,
# heads, scores). Elisa GPU 0 only (GPU 1: the Timestral orchestrator). The stops 10 20 40 60 80; after the trainer, on GPU 0:
# the 80k head first, then 10k, 20k, 40k, 60k; each head D2Z 15k (256 rows of 32,768 values), then the 3 scores of score.env.
RUN=$RUN
FLAGS="$flags"
CODE=$CF/code_$CODE8
GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
# The read token of the Hub on elisa (mode 600, not in the repository): run.sh, follow_heads.sh and score_one.sh export
# HF_TOKEN from it. They never print it.
HF_TOKEN_FILE=\${HF_TOKEN_FILE:-$CF/../cf-482/secrets/hf_token_agent.txt}
# Elisa GPU 0 only. The order of the PCI bus: the index of nvidia-smi.
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
# Start 2 (the orchestrator, 2026-12-20 about 20:40 UTC): start 1 ran out of memory in the backward of step 2 (20.35 GiB
# allocated and 1.94 GiB reserved but free). The allocator of PyTorch takes expandable segments: the flags and the math stay
# those of the brief. The trainer, the heads and the scores read this file.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STOP_K=\${STOP_K:-80}
STOPS="\${STOPS:-80 10 20 40 60}"
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=1
# The heads: train_head.py --covariates, D2Z 15k (the user, 2026-12-15 08:58:30 UTC), as run C with no --data-root: the Hub
# stream, with 4 chunks in flight (head_lookahead.py: the batches stay the same). The head reads the window and the patch of
# the save.
HEAD_FLAGS="$head_flags"
HEAD_LOOKAHEAD=4
HEAD_CODE=$CF/code_$CODE8
# The trainer reads the Hub: train_lookahead.py with 4 chunks in flight (the batches stay the same).
TRAIN_LOOKAHEAD=4
EOT
sed "s#^SCORE_CODE=/workspace/cf513/code_$CODE8\$#SCORE_CODE=$CF/code_$CODE8#" "$S/score.env" > "$D/score.env"
grep -q "^SCORE_CODE=$CF/code_$CODE8\$" "$D/score.env" || { echo "no SCORE_CODE code_$CODE8 in score.env"; exit 2; }
echo "== $D: $(ls "$D" | paste -sd' ')"
echo "== check 1: the FLAGS against run C ($OLD)"
python3 "$W/flags_check.py" "$S/run.env" "$D/run.env" --rep-weight --rep-positive --data-root
echo "== check 2: the L_rep FLAGS against R32 ($R32)"
python3 - "$CF/box_train/$R32/run.env" "$D/run.env" <<'PY'
import shlex, subprocess, sys
def flags(path):
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", path],
                         capture_output=True, text=True, check=True).stdout.split()
    return {t: (out[i + 1] if i + 1 < len(out) and not out[i + 1].startswith("--") else None)
            for i, t in enumerate(out) if t.startswith("--")}
r32, new = flags(sys.argv[1]), flags(sys.argv[2])
bad = 0
for k in ("--rep-weight", "--rep-positive"):
    ok = r32.get(k) == new.get(k) and new.get(k) is not None
    bad += not ok
    print(f"{k}: R32 {r32.get(k)}, new run {new.get(k)}: {'same' if ok else 'DIFFERENT'}")
print("PASS: the L_rep FLAGS are those of R32" if not bad else "FAIL")
sys.exit(bad)
PY
