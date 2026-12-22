# cf#513, 2026-12-22: lib_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): shared names of the runner scripts of cf-513az (source this file).
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
ROWS_TSV=/home/jupyter/cf_runs/cf-513/runner/box_az/rows_az.tsv
EXTRA_TSV=/home/jupyter/cf_runs/cf-513/runner/box_az/extra_heads_az.tsv
run_of() {  # row (or the id of an extra head job, extra_heads_az.tsv) -> run name (a row: the reference name with its suffix)
  local l suf ref
  l=$(grep -v '^#' "$ROWS_TSV" | awk -F'\t' -v r="$1" '$1 == r')
  if [ -z "$l" ]; then
    l=$(grep -v '^#' "$EXTRA_TSV" 2> /dev/null | awk -F'\t' -v r="$1" '$1 == r')
    [ -n "$l" ] || return 1
    cut -f2 <<< "$l"; return 0
  fi
  IFS=$'\t' read -r _ suf ref _ <<< "$l"
  if [ "$ref" = EL ]; then echo "$EL$suf"; else echo "$BS$suf"; fi
}
row_of() {  # run name -> row (or the id of an extra head job)
  local r
  for r in $(grep -v '^#' "$ROWS_TSV" | cut -f1) $(extra_ids); do [ "$(run_of "$r")" = "$1" ] && { echo "$r"; return 0; }; done
  return 1
}
extra_ids() { grep -v '^#' "$EXTRA_TSV" 2> /dev/null | cut -f1; }
stops_of() {  # row or extra id -> the stops of its head jobs (the rows: 10 20 40 80, the brief)
  local l
  l=$(grep -v '^#' "$EXTRA_TSV" 2> /dev/null | awk -F'\t' -v r="$1" '$1 == r')
  if [ -n "$l" ]; then cut -f4 <<< "$l"; else echo "10 20 40 80"; fi
}
all_rows() { grep -v '^#' "$ROWS_TSV" | cut -f1; }
short_of() {  # run name -> short name for logs (the row)
  local r; r=$(row_of "$1") && echo "row $r" || echo "$1"
}
prio_of() {  # extra id -> its priority (low: the last jobs of the queue), empty for a row
  grep -v '^#' "$EXTRA_TSV" 2> /dev/null | awk -F'\t' -v r="$1" '$1 == r {print $6}'
}
