# Runner notes: run_ablation_brief.md (cf#513, PR #523), box cf-513ba

Brief: /home/jupyter/cf_runs/cf-513/orchestrator/run_ablation_brief.md (101 lines). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#513`, one line at each event, with the credit. This runner: [e926b4].
Peers (shared queue ablation_claims/): cf-513ax runner [17c306] (name "experiment: https://github.com/jeremycochoy/contrastive-forecasting/issues/513 [parent: orchestrate-contrastive-forecasting-513]" + ref),
cf-513az runner [f7f73f]. Write no report (the goal of the user). Records on the branch (wt_box_ba, detached), PR comments on #523.

## Box

- cf-513ba = vast 67321925, 8x RTX 5090 32,607 MiB, Ontario, 5.65 USD/h, 224 CPUs (quota 215), 282 GB RAM, disk 1,300 GB,
  driver 595.91.07, torch 2.9.1+cu130. ssh -p 33045 root@76.71.90.228 (the same public IP as cf-513ax, another host).
- first_steps_ba.sh 12:35 (no Hub gate). Token: the other account (contrastive-forecasting/experiments/hf_token.txt) in
  /root/.cf513_hf_token. setup_ba.sh end 12:37:41 (all checks). code_f2c21236 MATCH 867b1101. hf_venv made (hub 2.8.0, xet 1.8.2).
- GPU tests f2c21236: 102 + 12 + 31 passed on each of the 8 GPUs (12:48).
- Tonk: tonk_bookings.txt (machine cf-513ba state setup; 8 GPU bookings 30,000 MiB, booked). Credit: credit_watch_ba.sh (each 20 min,
  event under 40 USD). 408.76 USD at 12:34.

## The copy (the row of the box table: from cf-513ax over the local network)

- Local network cf-513ax -> cf-513ba: 700 MB/s with 1 or 4 ssh streams (logs/local_net_test.log). Key /root/.ssh/id_ax on cf-513ba,
  its public key (comment cf-513ba-local-copy) in /root/.ssh/authorized_keys of cf-513ax (runner [17c306] told, OK).
- Orchestrator OK 12:40 with 4 conditions: (1) complete files only (.cache excluded: hf download moves a file to its final path only
  when complete); (2) the last pass after cf-513ax READY; (3) check_local_copy --sha256 PASS on cf-513ba before a trainer reads it;
  (4) if the rsync slows the Hub copy of cf-513ax by more than ~20 %, pause it until that copy ends.
- box/copy_from_ax.sh v2 on the box (/workspace/copy_from_ax.sh, log /workspace/logs/copy_gift.log): passes each 30 s; after the
  cf-513ax copy end one pass, then wait for /workspace/logs/AX_READY; then the last pass, count MATCH, "copy: end: rc 0".
  PAUSE file: /workspace/logs/PAUSE_RSYNC. ax_ready_ba.sh (elisa) writes AX_READY at READY_cf-513ax / "COPY DONE cf-513ax".
- pace_ba.sh: condition (4), 2 cycles OFF/ON 4 min, from 12:43 (logs/pace_ba.log, event RSYNC PACE OK or RSYNC PAUSE).
- 12:51:51 copy v3 (box PID 48127; v2 stopped in a pace OFF): after the pass that follows the end of the cf-513ax copy it writes
  /workspace/logs/COPY_SYNCED; the last pass (after AX_READY) logs "files changed in the last pass: N".
- ready_ba.sh v2 (12:51:55): at COPY_SYNCED the early check (check_local_copy --sha256 with hf_venv + head stream md5) during the
  check of cf-513ax; at "copy: end: rc 0" + count MATCH: N = 0 and early PASS -> READY, else the full check again on the final files.
  -> logs/READY_cf-513ba, event COPY DONE. (condition 3 of the orchestrator holds: the checked files are the final files.)

## Runs (the tools of box_ax, converted: only the box, the port, the label and the folder change)

- rows_ba.tsv = rows_ax.tsv; make_run_ba.sh; staged/ (19 rows, GPU 0) = box_ax/staged byte for byte; args_check_ba PASS 19/19.
- smoke_ba.sh (waits for READY + 8 GPU tests; 8 workers; logs/smoke_ba.txt, logs/SMOKE_DONE, event SMOKE TESTS), started 12:47.
- jobs_ba.sh (dispatcher of the shared queue; order: scores of my done heads, heads of S3 saves lowest step first, trainers in table
  order for rows in SMOKE_DONE; at a trainer: make_run_ba.sh into box_train/<run>, start_ba.sh, watch_ba.sh, end_copy_ba.sh).
  STARTED 12:52:55 (PID 3778899, = jobs_ax.sh md5 c970fd40 converted). A restart is safe while BUSY is empty; else BUSY_INIT.
  conv: sed box_ax->box_ba, cf-513ax->cf-513ba, ax_stop_table->ba_stop_table, _ax\b->_ba, 30302->33045, 67321908->67321925.
  The cf-513ax runner sends one line at each fix of its scripts: then convert again.
- head_sampler.sh in /workspace/cf513/ on the box (hand copy 12:52, as cf-513ax).
- Records: ba_stop_table.py, record_ba.sh <row> <k> <sha8>, commit_ba.sh <msg file>, stop_commit_ba.sh <row> <k> <sha8> (worktree
  runner/wt_box_ba, detached, made 12:50 at 674869ec). Each STOP COMPLETE of my claims: stop_commit_ba.sh, PR comment, message.
- Waiter: heartbeat_ba.sh <N lines> [MAX s] (key events + state), or wait_event_ba.sh (any line). Background task.
