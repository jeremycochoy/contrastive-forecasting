#!/bin/bash
# Make the folder of one run of cf#513 on elisa ($CF/box_train/<run>): run.env, score.env and the
# scripts of run_folder/ (run.sh, supervise.sh, stop_at.sh, follow_heads.sh, score_loop.sh).
# setup_box.sh copies it to the box. score.env stays editable on the box: score_loop.sh reads it at
# each pass (a new score code, more decodes).
# FLAGS is the command of the PR comment of the reviewed sha, without "python3 train.py". Round 3: one run
# on each box, with the threads of cf-513 on both boxes. setup_box.sh refuses a box whose CPU quota is
# below the sum of the threads.
# Round 4 (windows of 4,096 values): MAX_HEADS=1, because a run of 256 rows and one head fill about 28 GB of the
# 32.6 GB of an RTX 5090. CONTEXTS="full 1024": 2 B4 scores at each stop, each in its own folder.
#   RUN=<run> FLAGS="<flags>" CODE=code_<sha> [MAX_HEADS=2] [CONTEXTS=full] bash make_run.sh
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
RUN="${RUN:?}"; FLAGS="${FLAGS:?}"; CODE="${CODE:?}"
MAX_HEADS="${MAX_HEADS:-2}"; CONTEXTS="${CONTEXTS:-full}"
H="${BOX_H:-/workspace/cf513}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="$CF/box_train/$RUN"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
case " $FLAGS " in *" --run-name $RUN "*) ;; *) echo "FLAGS has no --run-name $RUN"; exit 2 ;; esac
mkdir -p "$DIR"
cp "$HERE"/run_folder/{run.sh,supervise.sh,stop_at.sh,follow_heads.sh,score_loop.sh} "$DIR/"
cat > "$DIR/run.env" <<ENV
# cf#513, $(date -u +%FT%TZ): the run, its command (the PR comment of the reviewed sha) and its box.
RUN=$RUN
FLAGS="$FLAGS"
CODE=$H/$CODE
GIFT_EVAL=/workspace/gift-eval-data
# The read token of the Hub of this box (root only, not in the repository): run.sh, follow_heads.sh and
# score_loop.sh export HF_TOKEN from it. No file: the anonymous stream.
HF_TOKEN_FILE=/root/.cf513_hf_token
STOP_K=\${STOP_K:-100}
STOPS="\${STOPS:-10 25 50 75 100}"
# The trainer, at most MAX_HEADS heads and one score at one time: 4 + MAX_HEADS x 3 + 4 threads at most
# (cpu.max of cf-513: 1536000 100000, 15.36 CPUs). setup_box.sh checks the CPU quota of the box.
# Round 3: 2 heads again with the Hub token (1 head while the boxes shared the anonymous limit of one IP).
# Round 4: 1 head on a box with a run of 4,096 values (the GPU memory).
TRAIN_THREADS=4
HEAD_THREADS=3
SCORE_THREADS=4
MAX_HEADS=$MAX_HEADS
ENV
cat > "$DIR/score.env" <<ENV
# cf#513: the score code and the decodes of score_loop.sh, read again at each pass. The results go to
# eval/<k>k/<decode>_<sha8 of SCORE_CODE>/. DECODE_FLAG=1 gives score.py --decode <decode> (a score
# code with that option). The code of round 3 has one decode, B4, and no --decode option.
SCORE_CODE=$H/$CODE
DECODES="b4"
DECODE_FLAG=0
# The contexts of each decode: full (the window of the backbone) or a count of values (score.py --context <n>).
# The score of a context <n> goes to eval/<k>k/<decode>_c<n>_<sha8 of SCORE_CODE>/ (decode label <decode>_c<n>).
CONTEXTS="$CONTEXTS"
ENV
echo "$(date -u +%FT%TZ) $DIR: $(cd "$DIR" && ls | tr '\n' ' ')"
cat "$DIR/run.env" "$DIR/score.env"
