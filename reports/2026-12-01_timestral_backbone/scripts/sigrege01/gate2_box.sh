#!/bin/bash
# cf#513, 2026-12-15: gate 2 of the code switch of the d192h8 run (fa01ce5e to 384eda78 at its 15k save), on any box
# (gate2_v.sh with no wait: cf-513ai has an RTX 4090, and the kernel configs of 384eda78 come from an RTX 5090).
# gates.py (scripts/head_speed/) dumps the frozen latents h, the query tokens q and the head gradient of 3 steps on the
# saved batches of cf-513ah (batches_000.pt, md5 aa7aee2f), with the 10k save of the d192h8 run:
#   old_fp32       code 04a7ce72, float32 and no TF32: the reference
#   old_as-trained code 04a7ce72 (the torch attention for head size 24), the dtypes of a head run
#   new_as-trained code 384eda78 (the fused kernel for head size 24), the dtypes of a head run
# compare: the relative L2 distance to the reference, the mean over the steps. The gate: for h, q and grad, the distance
# of new_as-trained is at most 1.1 x the distance of old_as-trained.
# Each dump waits for no score.py on the box (GPU memory).
#   cd /workspace/gate2 && setsid -f nohup bash gate2_box.sh >> out/gate2.log 2>&1 < /dev/null
set -uo pipefail
H=/workspace/cf513; G=/workspace/gate2; cd "$G" || exit 2
RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; BB=$H/$RUN/checkpoints/${RUN}_10k.pth
log() { echo "$(date -u +%FT%TZ) gate2: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s /root/.cf513_hf_token ]; then HF_TOKEN=$(cat /root/.cf513_hf_token); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
scores() { pgrep -c -f 'python3 .*/[s]core[.]py ' || true; }
log "start: backbone $BB (md5 $(md5sum < "$BB" | cut -d' ' -f1)), batches md5 $(md5sum < batches/batches_000.pt | cut -d' ' -f1)"
for job in "old_fp32 $H/code_04a7ce72 fp32" "old_as-trained $H/code_04a7ce72 as-trained" "new_as-trained $H/code_384eda78 as-trained"; do
  set -- $job
  while [ "$(scores)" -gt 0 ]; do sleep 30; done
  log "$1: dump (code $2, dtype $3); GPU memory in use $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  python3 gates.py dump "$2" "$BB" batches --dtype "$3" --out "out/$1.pt" -- --covariates > "out/$1.log" 2>&1
  log "$1: exit code $? ($(tail -n 1 "out/$1.log" | cut -c1-120))"
done
rm -f out/compare.jsonl
for pair in "old_as-trained old_fp32" "new_as-trained old_fp32" "new_as-trained old_as-trained"; do
  set -- $pair
  python3 gates.py compare "out/$1.pt" "out/$2.pt" >> out/compare.jsonl
done
python3 - << 'PY'
import json
rows = [json.loads(line) for line in open("out/compare.jsonl")]
d = {(r["a"].split("/")[-1][:-3], r["b"].split("/")[-1][:-3]): r for r in rows}
old, new = d[("old_as-trained", "old_fp32")], d[("new_as-trained", "old_fp32")]
for k in ("h", "q", "grad"):
    print(f"{k}: old as-trained {old[k]:.3e}, new as-trained {new[k]:.3e}, ratio {new[k] / old[k]:.3f}")
ok = all(new[k] <= 1.1 * old[k] for k in ("h", "q", "grad"))
print("GATE 2:", "PASS" if ok else "FAIL", "(the largest ratio must be 1.1 or less)")
PY
log "end"
