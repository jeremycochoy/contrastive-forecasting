#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md): the jobs that run on the head box cf-513at, for a new start of the dispatcher
# (jobs_at.sh). One line for each follow_heads.sh ("<GPU>=head:<run>:<k>", k from its STOPS) and each score_one.sh
# ("<GPU>=score:<run>:<k>:<label>"). The GPU: CUDA_VISIBLE_DEVICES of the process; the run: its working folder (the subshell
# of a head works in <run>/heads: then the parent folder). The subshells of one job give the same line: the lines are unique.
#   bash busy_jobs.sh   (on the box)
for pid in $(pgrep -f 'bash (follow_heads|score_one)[.]sh'); do
  [ -r "/proc/$pid/environ" ] || continue
  g=$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -n 1)
  d=$(readlink "/proc/$pid/cwd"); [ "$(basename "$d")" = heads ] && d=$(dirname "$d"); run=$(basename "$d")
  read -r -a a <<< "$(tr '\0' ' ' < "/proc/$pid/cmdline")"
  case "${a[1]:-}" in
    follow_heads.sh) echo "$g=head:$run:$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^STOPS=//p' | head -n 1)" ;;
    score_one.sh) echo "$g=score:$run:${a[2]}:${a[3]}" ;;
  esac
done | sort -u
