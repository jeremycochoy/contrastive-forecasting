#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): check 3 of the brief for one run on one GPU of cf-513av (check3_as.sh of box_as with
# attn_scale_check.py): one forward pass on a real batch at width 512, the attention scale of each layer = sqrt(32) / 64. The FLAGS
# and the CODE of run.env of the run folder (box_train/<run>), the first batch of the run. HUB=1: the first batch from the Hub stream
# (the same rows as the local copy: check_local_copy.py --sha256), so the check runs before the end of the copy. CONTROL=1: the
# FLAGS with no muP flag and --expect-fail (the test must fail: the scale 1 / 8). The log goes to logs/attn_scale_check_<run>[_hub]
# [_control].log, and one event line CHECK 3 PASS or CHECK 3 FAIL.
# CODE_OVERRIDE=<code folder on the box>: another code than CODE of run.env (its sha8 goes to the name of the log).
#   [HUB=1] [CONTROL=1] [CODE_OVERRIDE=...] setsid -f nohup bash check3_av.sh <run> <GPU> >> logs/check3_av.log 2>&1 < /dev/null
RUN=${1:?}; G=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; B=root@70.78.140.110; P=37502
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env")
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$CF/box_train/$RUN/run.env")
opt=""; tag=""
[ "${HUB:-0}" = 1 ] && { opt="--hub"; tag="_hub"; }
[ -n "${CODE_OVERRIDE:-}" ] && { CODE=$CODE_OVERRIDE; tag="${tag}_${CODE##*/code_}"; }
if [ "${CONTROL:-0}" = 1 ]; then
  FL="${FL/ --mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1 / }"; opt="$opt --expect-fail"; tag="${tag}_control"
  grep -q -- "--mup" <<< "$FL" && { echo "the control FLAGS hold a muP flag"; exit 2; }
fi
NAME=attn_scale_check_$RUN$tag
echo "$(date -u +%FT%TZ) check3 $RUN on GPU $G: code $CODE, options '${opt}', allocator '${ALLOC}'"
timeout 60 ssh -n $O -p $P $B "mkdir -p /workspace/cf513/checks" && scp -q $O -P $P "$W/attn_scale_check.py" $B:/workspace/cf513/checks/ || { echo "no copy"; exit 2; }
timeout 2400 ssh -n $O -p $P $B "cd /workspace/cf513/checks && export HF_TOKEN=\$(cat /root/.cf513_hf_token) HUGGING_FACE_HUB_TOKEN=\$(cat /root/.cf513_hf_token) NUMPY_MADVISE_HUGEPAGE=0; ${ALLOC:+PYTORCH_CUDA_ALLOC_CONF=$ALLOC} CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 python3 -W ignore attn_scale_check.py $CODE $opt -- $FL > /workspace/logs/$NAME.log 2>&1"
rc=$?
scp -q $O -P $P $B:/workspace/logs/$NAME.log "$L/$NAME.log"
last=$(grep -E "^attn_scale_check" "$L/$NAME.log" | tail -n 1 | cut -c1-300)   # the last line can be a warning of PyTorch at the exit
if [ "$rc" = 0 ] && { [ "$last" = "attn_scale_check: PASS" ] || [[ "$last" == "attn_scale_check (control, the test must fail): PASS"* ]]; }; then
  echo "$(date -u +%FT%TZ) CHECK 3 PASS $RUN$tag on cf-513av GPU $G: $last" >> "$L/events.log"
else echo "$(date -u +%FT%TZ) CHECK 3 FAIL $RUN$tag on cf-513av GPU $G: rc $rc, $last" >> "$L/events.log"; fi
echo "$(date -u +%FT%TZ) check3 $RUN$tag: rc $rc, $last"
