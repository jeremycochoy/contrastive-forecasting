#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): setup_au.sh of box_at for the box cf-513au (vast 67185863, 2x RTX 5090). Only the box,
# the label and the folder change. The text of setup_au.sh:
# (cf-513at) cf#513, 2026-12-21: setup_as.sh of box_as for cf-513au (2x RTX 5090, run_box_at_heads_brief.md), only the box, the label and the folder change. The text of setup_as.sh:
# setup_ap.sh for cf-513aq (the box of the fb32 run, run_w32k_p32fb_brief.md). The code and the
# run folders come later (the orchestrator, about 18:40 UTC: patch 32 first, then a new code commit). In order:
#   1. gcc and the GIFT-Eval seed at one time (setup_new_box.sh), then setup_base_box.sh with each of its checks;
#   2. the check folder /workspace/stage2_check (data.py and the index of code_3c5e53e4, check_local_copy.py,
#      head_batch_md5.py) for ready_am.sh;
#   3. no Hugging Face token in a login shell, in the HF cache or under /workspace/cf513 (the token stays in the
#      root-only file /root/.cf513_hf_token).
# The last line is "setup_am: end" or a FAIL line.
#   setsid -f nohup bash setup_au.sh >> logs/setup_au.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs; T=$CF/tools_sigrege01
S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts
BOX=root@159.48.242.3; PORT=51656; LABEL=cf-513au
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${TO:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_au: $*"; }
fail() { log "FAIL: $*"; exit 2; }
log "start"
x "mkdir -p /workspace/cf513" || fail "no ssh"
BOX=$BOX BOX_PORT=$PORT timeout 1900 bash "$T/seed_gift_eval.sh" >> "$L/seed_$LABEL.log" 2>&1 &
seed=$!
TO=600 x 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "$(date -u +%FT%TZ) apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "$(date -u +%FT%TZ) apt-get install gcc rc $?"; echo "$(date -u +%FT%TZ) $(gcc --version | head -n 1)"' > "$L/gcc_install_$LABEL.log" 2>&1
wait "$seed"
log "gcc: $(tail -n 1 "$L/gcc_install_$LABEL.log"); seed: $(tail -n 1 "$L/seed_$LABEL.log")"
out=$(BOX=$BOX BOX_PORT=$PORT timeout 3000 bash "$T/setup_base_box.sh" 2>&1); rc=$?
echo "$out" > "$L/setup_base_$LABEL.log"
[ "$rc" = 0 ] || fail "setup_base_box.sh exit code $rc"
for want in "pip rc 0" "gift-eval rc 0" "GIFT-Eval data md5 match" "imports rc 0"; do
  grep -qF "$want" <<< "$out" || fail "setup_base_box.sh gave no line '$want'"
done
log "setup_base_box.sh: pip, gift-eval, GIFT-Eval data md5 match, imports"
x "mkdir -p /workspace/stage2_check/code" && scp -q $O -P "$PORT" "$CF/code_3c5e53e4/data.py" "$CF/code_3c5e53e4/gift_pretrain_index.json.gz" "$BOX:/workspace/stage2_check/code/" \
  && scp -q $O -P "$PORT" "$S/box/check_local_copy.py" "$S/box/head_batch_md5.py" "$BOX:/workspace/stage2_check/" || fail "no check folder"
log "the check folder /workspace/stage2_check"
count=$(x "bash -lc 'env | grep -c -E \"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.\"'; ls ~/.cache/huggingface/token 2>/dev/null | wc -l; find /workspace/cf513 -name 'hf_token*' -type f -size +0c | wc -l" | paste -sd+ | bc)
[ "$count" = 0 ] || fail "a Hugging Face token in $count places (login env, HF cache, hf_token files)"
log "no Hugging Face token in a login shell, the HF cache or /workspace/cf513"
log "end"
