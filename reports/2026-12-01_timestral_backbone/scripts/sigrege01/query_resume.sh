#!/bin/bash
# The box side of wait_resume.sh (cf#513, the resume of the DropKey 0.25 run on cf-513n): the lines of query_run.sh,
# then the count of the head trainers and of the scores on the box, and the GPU memory total.
#   bash /workspace/cf513/query_resume.sh <run>
RUN="${1:?}"
bash /workspace/cf513/query_run.sh "$RUN" || exit $?
echo "busy $(pgrep -c -f 'python3 .*/[t]rain_head[.]py ') $(pgrep -c -f 'python3 .*/[s]core[.]py ')"
echo "gputotal $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')"
