#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC): the setup of the head box cf-513bl, as setup_bk.sh but with no
# GIFT-Eval data (no score runs there) and a disk of 19 GB: gcc (the compile of torch); the pinned packages of setup_base_box.sh
# (requirements_extra_b.txt, pip --no-deps, the package age rule); the imports of the head code; no Hugging Face token in a login shell,
# in the HF cache or under /workspace/cf513 (the token stays in the root-only file). The last line is "setup_bl: end" or a FAIL line.
#   setsid -f nohup bash setup_bl.sh >> logs/setup_bl.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; EB=/home/jupyter/cf_runs/rescore_normalised/extra_box
BOX=root@131.226.219.15; PORT=40087; LABEL=cf-513bl
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${TO:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_bl: $*"; }
fail() { log "FAIL: $*"; exit 2; }
log "start"
x "mkdir -p /workspace/cf513 /workspace/logs" || fail "no ssh"
TO=600 x 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "$(date -u +%FT%TZ) apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "$(date -u +%FT%TZ) apt-get install gcc rc $?"; echo "$(date -u +%FT%TZ) $(gcc --version | head -n 1)"' > "$L/gcc_install_$LABEL.log" 2>&1
log "gcc: $(tail -n 1 "$L/gcc_install_$LABEL.log")"
timeout 120 scp -q -P "$PORT" $O "$EB/requirements_extra_b.txt" "$BOX:/workspace/requirements_extra_b.txt" || fail "no copy of the requirements"
out=$(TO=1800 x "PIP_UPLOADED_PRIOR_TO=P7D pip install -q --no-cache-dir --no-deps -r /workspace/requirements_extra_b.txt > /workspace/pip_install.log 2>&1; echo pip rc \$?; tail -n 3 /workspace/pip_install.log; df -BG --output=avail /workspace | tail -n 1")
echo "$out" > "$L/pip_$LABEL.log"
grep -q "pip rc 0" <<< "$out" || fail "pip: $(paste -sd'|' <<< "$out" | cut -c1-300)"
log "pip rc 0, free disk after pip: $(tail -n 1 <<< "$out" | tr -d ' ')"
imp=$(x "cd /root && python3 -c 'import torch, numpy, pandas, scipy, pyarrow, gluonts, huggingface_hub; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)'; echo imports rc \$?")
log "imports: $(paste -sd' ' <<< "$imp")"
grep -q "imports rc 0" <<< "$imp" || fail "imports"
count=$(x "bash -lc 'env | grep -c -E \"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.\"'; ls ~/.cache/huggingface/token 2>/dev/null | wc -l; find /workspace/cf513 -name 'hf_token*' -type f -size +0c | wc -l" | paste -sd+ | bc)
[ "$count" = 0 ] || fail "a Hugging Face token in $count places (login env, HF cache, hf_token files)"
log "no Hugging Face token in a login shell, the HF cache or /workspace/cf513"
log "end"
