#!/bin/bash
# Start the training of #489, or its cooldown, on its box: start_box.sh of #482 with the settings
# of #489. Run it from the folder of deploy_tools.sh.
#   - The stops are those of dark green: 8 stops for the training, and 140, 150 and 166k for the
#     cooldown. After a resume on a new box, give STOPS the stops with no score yet.
#   - The supervisor starts the trainer up to 20 times (the reference: 5). A read of the Hub that
#     fails (an HTTP 429 too) is tried again for about an hour before it stops the trainer.
#   - The box sends to S3 (manual/cf_runs/cf-489/) the backbone of each save, the optimizer file of
#     the newest stop and, always, the optimizer file of 125k: the cooldown starts from it.
# For the cooldown, run setup_box.sh with RUN=<the cooldown run> first, then put its save on the box:
#   python3 s3_box_copy.py init <run> <box> <port> --card cf-489 --step 125 --to-run <the cooldown run>
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> SHORT=<short> LABEL=<label> ID=<vast id> bash start_run.sh
set -euo pipefail
RUN="${RUN:?}"
export CF="${CF:-/home/jupyter/cf_runs/cf-489}"
export MAX_STARTS="${MAX_STARTS:-20}"
export S3_ARGS="${S3_ARGS:---card cf-489 --keep-optimizer 125 --every-save}"
case "$RUN" in
  *_cd125to1em6) export STOPS="${STOPS:-140 150 166}" ;;
  *) export STOPS="${STOPS:-10 25 50 75 100 125 150 166}" ;;
esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start_box.sh"
