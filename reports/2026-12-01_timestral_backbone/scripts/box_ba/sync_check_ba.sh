#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): do the copies in runner/box_ba still equal the scripts of runner/box_ax (runner [17c306])
# after the conversion (box_ax->box_ba, cf-513ax->cf-513ba, ax_stop_table->ba_stop_table, _ax->_ba, port 30302->33045, instance
# 67321908->67321925)? The added source line of each copy, the watch log name and the 2 more keys of heartbeat_ba.sh do not count.
# One line for each file: same or DIFF.
#   bash sync_check_ba.sh
W=/home/jupyter/cf_runs/cf-513/runner/box_ba; AX=/home/jupyter/cf_runs/cf-513/runner/box_ax; cd "$W" || exit 2
conv() { sed -e 's#box_ax#box_ba#g' -e 's#cf-513ax#cf-513ba#g' -e 's#ax_stop_table#ba_stop_table#g' -e 's#jobs_ax_v\([0-9]\+\)#jobs_ba_v\1#g' -e 's#extra_heads_ax#extra_heads_ba#g' -e 's#_ax\b#_ba#g' -e 's#30302#33045#g' -e 's#67321908#67321925#g' "$1"; }
for f in heartbeat2_ax.sh loss_up_ax.py extra_heads_ax.tsv jobs_ax_v11.sh copy_code_tar_ax.sh lib_ax.sh make_run_ax.sh args_check_ax.py smoke_ax.sh smoke_ax.py start_ax.sh jobs_ax.sh watch_ax.sh end_copy_ax.sh heartbeat_ax.sh ax_stop_table.py record_ax.sh commit_ax.sh stop_commit_ax.sh rows_ax.tsv smoke_box.sh pull_head_v4.sh head_sampler.sh oom_guard_box.sh train_sampler.sh first_steps.py first_save_check.py head_rate.py box/stop_next_save.sh; do
  case $f in ax_stop_table.py) n=ba_stop_table.py ;; rows_ax.tsv) n=rows_ba.tsv ;; extra_heads_ax.tsv) n=extra_heads_ba.tsv ;; jobs_ax_v11.sh) n=jobs_ba_v11.sh ;; copy_code_tar_ax.sh) n=copy_code_tar_ba.sh ;; *_ax.*) n=${f/_ax/_ba} ;; *) n=$f ;; esac
  case $f in *_ax.py|ax_stop_table.py) mine=$(sed '1s#^"""cf\#513, 2026-12-22: [^ ]* of box_ax (runner \[17c306\]) for cf-513ba: only the box, the port, the label and the folder change.$#"""#' "$n" | sed '1{N;s#^"""\n#"""#}') ;; *_ax.sh|jobs_ax_v11.sh) mine=$(sed 2d "$n") ;; *) mine=$(cat "$n") ;; esac
  { [ "$f" = jobs_ax.sh ] || [ "$f" = jobs_ax_v11.sh ]; } && mine=$(sed 's#watch_ba_#watch_ax_#g' <<< "$mine")
  { [ "$f" = heartbeat_ax.sh ] || [ "$f" = heartbeat2_ax.sh ]; } && mine=$(sed -e "s/^KEY='RSYNC|AX READY|/KEY='/" -e 's/NOTE \\(no stop/NOTE (no stop/' <<< "$mine")
  [ "$f" = jobs_ax_v11.sh ] && mine=$(sed 's/^SPECIALS="${SPECIALS-}" .*/SPECIALS="resblock30k linear15k"   # v9: the 2 heads of the appendix on the 80k save of [E+Lrep]/' <<< "$mine")   # cf-513ba: SPECIALS empty
  if [ "$(conv "$AX/$f")" = "$mine" ]; then echo "same: $n"; else echo "DIFF: $n"; fi
done
for f in "$AX"/*.sh "$AX"/*.py; do b=$(basename "$f"); case $b in setup_ax.sh|ready_ax.sh|gpu_tests_ax.sh|gpu_tests_box.sh|credit_watch_ax.sh|flags_check.py) continue ;; esac
  grep -q -F "$b" "$0" || echo "NEW in box_ax: $b"; done
