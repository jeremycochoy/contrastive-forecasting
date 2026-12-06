#!/bin/bash
# The code of the B4 scores of cf#513 at the 3 commits that scored the window 4,096 contrastive loss runs: 76227923 (the 10k
# and 25k scores of the reference timestral_w4096_tau03), 0ea3a758 (its 50k and 75k scores) and fc028619 (each score
# of timestral_w4096_tau03_sigrege01). For each Python file at the root of the repository that score.py reads (score.py,
# train_head.py for the head, model.py, timestral_blocks.py and kernels.py for the backbone, data.py, loss.py): the md5
# at each commit, the diff statistics, and the full diff of 76227923..0ea3a758 in <out>.diff.
#   bash score_code_check.sh <repository> <out prefix>
set -euo pipefail
REPO="${1:?}"; OUT="${2:?}"
FILES="score.py train_head.py model.py timestral_blocks.py kernels.py data.py loss.py"
{
  echo "md5 (first 8 characters) of each file at each commit; '-' = no file"
  printf '%-20s %-10s %-10s %-10s\n' file 76227923 0ea3a758 fc028619
  for f in $FILES; do
    row=$(printf '%-20s' "$f")
    for c in 76227923 0ea3a758 fc028619; do
      m=$(git -C "$REPO" show "$c:$f" 2> /dev/null | md5sum | cut -c1-8) || true
      git -C "$REPO" cat-file -e "$c:$f" 2> /dev/null || m=-
      row="$row $(printf '%-10s' "$m")"
    done
    echo "$row"
  done
  echo
  echo "git diff --stat 76227923 0ea3a758:"; git -C "$REPO" diff --stat 76227923 0ea3a758 -- $FILES
  echo
  echo "git diff --stat 0ea3a758 fc028619 (empty: the same files):"; git -C "$REPO" diff --stat 0ea3a758 fc028619 -- $FILES
} > "$OUT.txt"
git -C "$REPO" diff 76227923 0ea3a758 -- $FILES > "$OUT.diff"
cat "$OUT.txt"
