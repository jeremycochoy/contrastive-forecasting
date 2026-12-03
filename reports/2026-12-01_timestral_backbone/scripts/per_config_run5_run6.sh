#!/bin/bash
# The scores of runs 5 and 6 (window 4,096) at one stop, configuration by configuration, in the layout of
# results/per_config_10k_run5_run6.txt: B4 with the full context (b4) and with --context 1024 (b4_c1024), first
# against the references of #486 (scripts/box/per_config.py), then against the run of 1,024 values with the same
# loss at the same stop (scripts/per_config_pair.py: run 3 or run 4). Run from the report folder:
#   bash scripts/per_config_run5_run6.sh 75 > results/per_config_75k_run5_run6.txt
set -euo pipefail
K="${1:?stop in thousands}"
REF=../2026-11-28_reconstruction_head/results/step4_per_config
one() {  # the score folder of a label: results/<run>/eval/<k>k/<label>_<sha8>/ (one score code per stop)
  local d; d=$(ls -d results/$1/eval/${K}k/*/ | grep -E "/$2_[0-9a-f]{8}/\$")
  [ "$(echo "$d" | wc -l)" = 1 ] && [ -n "$d" ] || { echo "not one score folder: $1 $2 ${K}k" >&2; exit 1; }
  echo "$d"
}
sha() { basename "$(one "$1" "$2")" | sed "s/^$2_//"; }
echo "# The ${K}k scores of runs 5 and 6 (window 4,096; code $(sha run5 b4)) configuration by configuration, B4 with the full"
echo "# context (b4) and with --context 1024 (b4_c1024). First against the references of #486 (scripts/box/per_config.py),"
echo "# then against the run of 1,024 values with the same loss at ${K}k (scripts/per_config_pair.py: run 3 or run 4)."
for r in run5 run6; do
  for l in b4 b4_c1024; do
    echo
    python3 scripts/box/per_config.py "$(one $r $l)all_results.csv" "$REF" "$K"
  done
done
for p in "run5 run3" "run6 run4"; do
  set -- $p
  for l in b4 b4_c1024; do
    echo
    python3 scripts/per_config_pair.py "$(one $1 $l)all_results.csv" "$(one $2 b4)all_results.csv" \
      "$1 ($l), ${K}k" "$2 (b4), ${K}k"
  done
done
