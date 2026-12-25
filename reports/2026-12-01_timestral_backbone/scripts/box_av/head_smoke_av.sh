#!/bin/bash
# cf#513, 2026-12-22 (the orders of the orchestrator of about 20:45 and 22:40 UTC): the 20-step head smoke test of an ablation row on a GPU of
# cf-513av: "train_head.py of [the code of the run], the HEAD_FLAGS of [E+Lrep], batch as in a real head". In order: the save pair of the
# stop from S3 to /workspace/cf513/<run>/checkpoints/ of cf-513av (seed_save_to_head_box.py --wait: the ETags checked); smoke_head.py
# (train_head.py that ends after 20 steps and prints the peak of torch) in a throwaway folder /workspace/headsmoke/<run>, with the code
# of the run and the HEAD_FLAGS; the throwaway folder goes (the save pair stays: a later head reads it). The event HEAD SMOKE with the peak.
#   bash head_smoke_av.sh <run> <k> <code sha8> <GPU|auto> >> logs/head_smoke_av.log 2>&1
RUN=${1:?}; K=${2:?}; SHA=${3:?}; G=${4:?}
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; B=root@70.78.140.110; P=37502; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) head_smoke ${RUN##*_ab} ${K}k: $*"; }
HF=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_FLAGS"' _ "$CF/box_train/$RUN/run.env")
log "the pair from S3 (wait for it)"
timeout 7200 "$PY" "$CF/runner/seed_save_to_head_box.py" "$RUN" "$B" "$P" "$K" --wait 2>&1 | tail -n 3
save=$(timeout 60 ssh -n $O -p $P $B "ls $H/$RUN/checkpoints/ 2> /dev/null | grep -E '^${RUN}(_r[0-9]+)?_${K}k\.pth\$' | sort -V | tail -n 1")
[ -n "$save" ] || { log "no save on the box"; exit 2; }
if [ "$G" = auto ]; then   # GPU 2 or 3: the one with less memory in use at this time
  G=$(timeout 60 ssh -n $O -p $P $B "nvidia-smi -i 2,3 --query-gpu=index,memory.used --format=csv,noheader,nounits" | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
  log "GPU $G (auto: the less used of GPU 2 and 3)"
fi
scp -q $O -P $P "$W/smoke/smoke_head.py" "$B:/workspace/smoke_head.py"
out=$(timeout 1800 ssh -n $O -p $P $B "T=/workspace/headsmoke/$RUN; mkdir -p \$T && cd \$T && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 NUMPY_MADVISE_HUGEPAGE=0 timeout 1500 python3 /workspace/smoke_head.py $H/code_$SHA/train_head.py --backbone $H/$RUN/checkpoints/$save --head resblock $HF > head.log 2>&1; echo \"rc \$?\"; grep -E '^smoke head:|resblock head|Error' head.log | tail -n 3; cp head.log /workspace/logs/headsmoke_${RUN##*_ab}_${K}k.log; cd /workspace && rm -rf \$T")
echo "$out"
peak=$(grep -o -E "reserved [0-9,]+ MiB" <<< "$out" | tr -d ',' | awk '{print $2}')
echo "$(date -u +%FT%TZ) HEAD SMOKE ${RUN##*_ab} ${K}k (code $SHA, cf-513av GPU $G, 20 steps of 256 windows): $(grep -E '^smoke head:' <<< "$out" | cut -c13-200)" >> "$L/events.log"
log "end: peak reserved ${peak:-?} MiB"
