#!/bin/bash
# The base of a rented box of #489: the python packages of cf-recon (its pip freeze without torch
# and the NVIDIA packages, which the image has), gift-eval and the GIFT-Eval data of elisa. It is
# setup_hp64_box.sh of #425 with these changes:
#   - No score code: that script copies the score code with the shared Hugging Face token, and the
#     box of #489 gets no token.
#   - The package age rule. pip installs only the pinned versions of the file, with no dependency
#     (package_ages.py: each one is more than 7 days old), and a pip that has the option refuses a
#     newer version. A .pth file gives gift-eval to python. "pip install -e" of #425 makes a build
#     environment with the newest hatchling of PyPI.
# setup_box.sh runs it and checks its lines.
#   BOX=root@<ip> BOX_PORT=<port> bash setup_base_box.sh
set -uo pipefail
EB="${EB:-/home/jupyter/cf_runs/rescore_normalised/extra_box}"
DATA="${DATA:-/home/jupyter/workspaces/gift-eval-data}"
BOX="${BOX:?}"; BOX_PORT="${BOX_PORT:?}"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
XS="ssh -p $BOX_PORT $OPTS"
x() { timeout 1800 ssh -n -p "$BOX_PORT" $OPTS "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $*"; }

log "box: $(x 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; cat /sys/fs/cgroup/cpu.max; nproc; df -BG /workspace | tail -n 1; python3 -c "import torch; print(torch.__version__)"' | tr '\n' ' ')"
x "mkdir -p /workspace/hp64/ff /root/workspaces" || exit 2
rsync -a -e "$XS" "$EB/requirements_extra_b.txt" "$BOX:/workspace/requirements_extra_b.txt" < /dev/null || exit 2
rsync -a -e "$XS" "$EB/gift-eval/" "$BOX:/root/workspaces/gift-eval/" < /dev/null && log "gift-eval copied"
x "PIP_UPLOADED_PRIOR_TO=P7D pip install -q --no-deps -r /workspace/requirements_extra_b.txt > /workspace/pip_install.log 2>&1; echo pip rc \$?; tail -n 3 /workspace/pip_install.log; pip --version"
x "python3 -c 'import site; open(site.getsitepackages()[0] + \"/gift_eval_src.pth\", \"w\").write(\"/root/workspaces/gift-eval/src\\n\")'; echo gift-eval rc \$?"
rsync -a --partial -e "$XS" "$DATA/" "$BOX:/workspace/gift-eval-data/" < /dev/null \
  && log "GIFT-Eval data copied: $(x 'du -sh /workspace/gift-eval-data' | cut -f1)"
sums='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum'
[ "$(cd "$DATA" && bash -c "$sums" | cut -c1-32)" = "$(x "cd /workspace/gift-eval-data && $sums" | cut -c1-32)" ] \
  && log "GIFT-Eval data md5 match" || log "GIFT-Eval data md5 MISMATCH"
x "cd /root && python3 -c 'import torch, gluonts, datasets, gift_eval; print(torch.__version__, torch.cuda.is_available())'; echo imports rc \$?"
log "base end"
