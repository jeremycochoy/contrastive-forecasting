#!/bin/bash
# The box side of wait_pause.sh (cf#513, a run with pause_loop.sh): the lines of query_resume.sh, then the last line of
# logs/pause_loop.log.
#   bash /workspace/cf513/query_pause.sh <run>
RUN="${1:?}"
bash /workspace/cf513/query_resume.sh "$RUN" || exit $?
echo "pause $(tail -n 1 /workspace/cf513/$RUN/logs/pause_loop.log 2> /dev/null | cut -c1-200)"
