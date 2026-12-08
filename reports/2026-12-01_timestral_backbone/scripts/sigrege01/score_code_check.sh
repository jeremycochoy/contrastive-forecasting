#!/bin/bash
# The code of the B4 scores of cf#513 at some commits: by default the 3 commits that scored the first window 4,096 contrastive
# loss runs, 76227923 (the 10k and 25k scores of the reference timestral_w4096_tau03), 0ea3a758 (its 50k and 75k scores)
# and fc028619 (each score of timestral_w4096_tau03_sigrege01). With commits as arguments (collect.sh: the score code of
# the run first, then the score codes of its compared runs), these commits. For each Python file at the root of the
# repository that score.py reads (score.py, train_head.py for the head, model.py, timestral_blocks.py and kernels.py for
# the backbone, data.py, loss.py): the md5 at each commit, the diff statistics of each commit against the next one, and
# the full diff of the first 2 commits in <out>.diff.
#   bash score_code_check.sh <repository> <out prefix> [<commit> <commit> ...]
set -euo pipefail
REPO="${1:?}"; OUT="${2:?}"; shift 2
COMMITS=("$@"); [ "${#COMMITS[@]}" -ge 2 ] || COMMITS=(76227923 0ea3a758 fc028619)
FILES="score.py train_head.py model.py timestral_blocks.py kernels.py data.py loss.py"
{
  echo "md5 (first 8 characters) of each file at each commit; '-' = no file"
  row=$(printf '%-20s' file); for c in "${COMMITS[@]}"; do row="$row $(printf '%-10s' "${c:0:8}")"; done; echo "$row"
  for f in $FILES; do
    row=$(printf '%-20s' "$f")
    for c in "${COMMITS[@]}"; do
      m=$(git -C "$REPO" show "$c:$f" 2> /dev/null | md5sum | cut -c1-8) || true
      git -C "$REPO" cat-file -e "$c:$f" 2> /dev/null || m=-
      row="$row $(printf '%-10s' "$m")"
    done
    echo "$row"
  done
  for i in $(seq 1 $(( ${#COMMITS[@]} - 1 ))); do
    a=${COMMITS[$((i - 1))]}; b=${COMMITS[$i]}
    stat=$(git -C "$REPO" diff --stat "$a" "$b" -- $FILES)
    echo
    if [ -n "$stat" ]; then echo "git diff --stat ${a:0:8} ${b:0:8}:"; echo "$stat"
    else echo "git diff --stat ${a:0:8} ${b:0:8} (empty: the same files):"; fi
  done
} > "$OUT.txt"
git -C "$REPO" diff "${COMMITS[0]}" "${COMMITS[1]}" -- $FILES > "$OUT.diff"
cat "$OUT.txt"
