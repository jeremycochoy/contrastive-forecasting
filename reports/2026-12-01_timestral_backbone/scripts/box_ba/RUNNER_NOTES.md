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

## State at 13:50 UTC

- READY 13:31:19 (copy end 13:29:55, 0 files changed in the last pass; sha256 PASS 6370/6370). Copy key removed from both boxes.
- Smoke: 17/19 PASS; rows 6 (GRU) and 10 (dropout 0.1) CUDA OOM at batch 64 (same on cf-513ax): not started (orchestrator told).
- Claims of cf-513ba (13:33:56): rows 12 GPU 0, 13 GPU 1, 16 GPU 2, 17 GPU 3, 18 GPU 4, C4 GPU 5, C5 GPU 6, C6 GPU 7.
  cf-513ax: rows 0, 1, 2, 3, 4, 8, 9, 11. Open: C7 (cf-513az).
- Rows 18 and C4: the first start aborted (13:33:57, empty code md5: ssh refused with 8 parallel starts); second start 13:37 by hand.
- jobs_ba.sh v2 (= jobs_ax.sh v2) since 13:38:18 with BUSY_INIT of the 8 trainers (command: logs/jobs_ba_cmd.txt).
- TRAINER START: 2.83-3.55 steps/s, data wait 2-3 %, peak 19,962-23,822 MiB; 1k checks PASS x8. 80k near 21:10 UTC.
- Tonk: keys fixed (tonk_bookings.txt); machine running; 8 bookings running with the trainer PIDs.
- Records: start_record.txt x8 + box_record_cf-513ba.txt, commit 4a49c88a. PR comment 7953285826 (logs/pr_comment_start.md).
- Next: heads of my runs go to free GPUs of other boxes (queue order); my GPUs take jobs when my trainers end (~21:10).
  At each STOP COMPLETE of a head that cf-513ba claims: stop_commit_ba.sh <row> <k> f2c21236, PR comment, one line + credit.
  At NO JOB: tell the orchestrator "cf-513ba has no job" (after the final records and the Tonk retract).

## 14:15 UTC: the [BN] head jobs (order of the orchestrator, about 14:1x UTC)

- [BN] = timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k (trained on cf-513av, code f2c21236):
  head jobs at 20k (near 15:00), 40k (near 18:00), 80k (near 21:00) in the shared queue, claim ablation_claims/<run>_<k>k. HEAD_FLAGS of
  box_train/<BN>/run.env = those of [E+Lrep] (checked). Records to results/<BN>/, compared with blue with the sphere (stop_commit_ba.sh BN <k> f2c21236).
- jobs_ba_v3.sh (= jobs_ax_v3.sh converted, extra_heads_ba.tsv, lib_ba.sh with extra_ids/stops_of) since 14:14:47 (PID 81370), the same
  BUSY_INIT (logs/jobs_ba_cmd.txt). sync_check_ba.sh: 26 copies = box_ax (14:16).

## 15:43 UTC: the stop rule of the orchestrator (about 15:4x UTC)

- "For a slow rise, send a message only, with no automatic stop. An ablation row must reach 80k with its heads. The automatic stops stay
  for NaN, inf and EMERGENCY. Send me one line if row 12 passes +25 % over its lowest 1k block, with the loss terms." (all rows)
- watch_ba.sh v2 (= watch_ax.sh v2; loss_up_ba.py gives the event LOSS UP with the terms); the 8 v1 watchers stopped by PID; 8 new ones
  since 15:43 (logs/watch_ba_<row>.log). Waiter: heartbeat2_ba.sh (wakes also on LOSS UP and NOTE). At LOSS UP: one line to the orchestrator.
- sshd of the box: MaxStartups 100:30:200, MaxSessions 100 (14:3x UTC).

## 18:51 UTC: the low SC heads and the new head order (orders of the orchestrator, about 18:3x-18:5x UTC)

- 9 low-priority head jobs: [SC64] 20 40 60 80 and [SC128b] 10 20 40 60 80 (extra_heads_ba.tsv column 6 "low"): the LAST jobs, only
  when no other job is open. HEAD_FLAGS of [E+Lrep] (the local copy), HEAD_LOOKAHEAD=, MAX_HEADS=8 in their box run folders.
- Head order (the credit may end first): 10k, then 40k, then 80k, then 20k heads (rows and [BN]); then the SC heads. A running head keeps running.
- jobs_ba_v5.sh (= jobs_ax_v5.sh converted, STOPS="10 40 80 20 60") since 18:51:37 (PID 1531309), the same BUSY_INIT.

## 20:41 UTC: the queue change of the orchestrator (20:40 UTC, money)

- Cancelled (claim folders "cancelled by the orchestrator"): the 20k heads of all rows and [BN]; the small-model heads at 10k-60k.
  Open order: 10k, 40k, 80k heads (rows, [BN]), then the 80k heads of [SC64]/[SC128b]. Row 6 trains on cf-513bb (its heads later,
  only if the peak fits 32 GB); row 10 waits. PR #523 merged (2edcbec4): records stay on the branch; a new PR comes.
- jobs_ba_v6.sh (= jobs_ax_v6.sh, HEAD_SKIP "6 10") since 20:41:39, BUSY_INIT with GPU 2 = head C5 10k (logs/jobs_ba_cmd.txt).
- Row 16 ended at 80k 19:54 (RUN END IN S3). GPU 2: head C5 10k (2.28 steps/s, peak 28,760 MiB) since 19:56.
- WHEN THE BOX HAS NO JOB LEFT: tell the orchestrator at once (it destroys the box by hand). Before: records, Tonk retract.

## 21:07 UTC: the orders of the user via the orchestrator (21:05 UTC)

- Credit 284 USD: all 27 cancelled heads are back. Order: 10k, 40k, 80k, then 20k heads (rows, [BN]); then the small models, each
  80k, 60k, 40k, 20k, 10k. Keep every GPU busy. The drain by price: cf-513az (< 16 open jobs) first, cf-513ba (< 8 open jobs), cf-513ax
  last. Draining: no new claim, the running jobs and the scores of my heads end, then tell the orchestrator "cf-513ba has no job".
  Rows 6 and 10: heads only when the orchestrator says they fit 32 GB.
- jobs_ba_v7.sh (DRAIN_BELOW=8, HEAD_SKIP "6 10") since 21:07:38 (PID 2719118), command in logs/jobs_ba_cmd.txt. At a later restart
  after the event DRAIN: DRAINING=1.
- Stops of my rows scored on cf-513az: row 12 10k (562e46ac), row 13 10k (bc7d6c10); az does 10k of 16, 17, 18, C4 too.
- PR comments: the new PR of the branch if it exists (gh pr list --head feature/contrastive-forecasting-513-sigrege01), else #523 (merged 2edcbec4).

## 22:5x UTC: stop records

- PR comments: #527 from now (the order of 22:5x UTC). The C5 10k comment: #523 (7970743273) and again on #527.
- At each STOP COMPLETE of a head of cf-513ba: `bash stop_done_ba.sh <run> <k>` (stop_commit_ba.sh, PR comment on the open PR of the
  branch, a LINE for the orchestrator), then the message with the credit, and one line to the owner runner of the run:
  cf-513ax runner [17c306] (uds 3645925): rows 0, 1, 2, 3, 4, 8, 9, 11; cf-513az runner [f7f73f] (uds 3646152): row C7;
  [BN]: cf-513av runner [a4b44e]; [SC64]/[SC128b]: cf-513aw runner. My own runs: rows 12, 13, 16, 17, 18, C4, C5, C6.
- Done: C5 10k (e6c7164d): 1.3521/0.9250, 1.3071/0.8992, 1.3140/0.8895 (worse 6 of 6 vs blue with the sphere).

## 23:58 UTC: row 10 heads (the orchestrator, 23:55 UTC)

- The dropout heads fit 32 GB (26,138 MiB): normal heads, order 10k, 40k, 80k, 20k, claim names <row 10 run>_<k>k, code df669ea0 for
  head and scores (box_train/<run>/run.env HEAD_CODE, score.env SCORE_CODE). Never the GRU heads (> 52 GB).
- code_df669ea0 on cf-513ba (copy_code_tar_ba.sh from runner/box_av/code_df669ea0): MATCH 72f8022e (23:56:59).
- jobs_ba_v8.sh (DRAIN_BELOW=8, HEAD_SKIP "6", SSHA per run) since 23:58:51, BUSY_INIT of 4 scores and 4 heads (logs/jobs_ba_cmd.txt).
  A restart needs every running job in BUSY_INIT (scores too): read them from the box (nvidia-smi PIDs, cmdline, cwd) and never
  stop the dispatcher during a head start (the seed of a save from S3).
- stop_done_ba.sh v2: the score code of the run from box_train/<run>/score.env (default f2c21236).
- Done since 22:50: C6 10k (71813a48), row 3 40k (80259308), row 11 40k (ea6bf37f).
- 00:3x UTC: cf-513ax v10 (SPECIALS of cf-513ax, PRIO_HEADS SC64:80 SC128b:80, both claimed by cf-513ax): no effect on cf-513ba, so v8 stays. A restart: kill only the MAIN dispatcher PID (parent 1); pgrep also matches its HEAD START subshells. Records by others: C4 40k (az 40c15724), 17 40k (ax 4c584ff4), 18 40k (ax 4b46aee8), C6 40k (ax 77f5423e). Mine: 12 40k (50f7d614), 13 40k (f8f00b4a), 16 40k (88ddff4d), C5 40k (12f492ea).

## 02:08 UTC: rows C0 and L9 (the orchestrator, 01:55 UTC)

- Row C0 = blue seed 2 (_abC0_seed2, BS, --seed 2; its trainer on cf-513be): its heads are jobs of the paper. L9 = the 9+9 run
  (timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k, code df669ea0, stops 10 20 40 80 130): low
  group with the SC heads, lowest step first. rows_ba.tsv, extra_heads_ba.tsv, ba_stop_table.py (60, 130) = box_ax.
- jobs_ba_v11.sh (= jobs_ax_v11.sh with SPECIALS empty: the appendix heads belong to cf-513ax) since 02:08:00, main PID in
  logs/jobs_ba.pid (1522898). Restart: wait until the last claim has its "S3 ETag" line, kill only the main PID, then
  BUSY_INIT="$(bash busy_now_ba.sh)" (from the GPU processes), DRAIN_BELOW=8 HEAD_SKIP="6".

## 03:20 UTC: the fill rule of the drain (the orchestrator, 03:1x UTC)

- "A free GPU of a draining box still claims an open job when that job will end (head and its scores) before the last running job of
  the box." jobs_ba_v12.sh = v11 + last_end/fits/job_len (15k head + scores 9,000 s, SC64/SC128b 3,600 s, L9 18,000 s; a running
  head ends at its log ETA + 2,400 s, a score at now + 1,800 s; no running job: no claim; no trainer in the drain). Since 03:20:25,
  main PID in logs/jobs_ba.pid (2189855). The sync check compares v11 (v12 is mine only). Tested: /tmp/test_fill.sh.
- Done since 02:20: rows 1 (a312538b), 2 (a0bb0b8a), 3 (3456f485), 11 (23fed3e9), 9 (2e70ce3b), 16 (181688e4), C5 (b75bcf1e) at 80k.
- Restart rule: the main PID is in logs/jobs_ba.pid. After a kill, its HEAD START subshells get parent 1 (not a second main).

## 2026-12-23 06:2x UTC: END

- All 24 head claims of cf-513ba recorded (the row 8 80k one late: my waiter read the line count after the work on the stop before;
  the next runner: keep the last line number that was handled). The 8 trainers at 80k in S3. Drain 05:41, no job 06:15.
- end_logs_ba.sh done; the dispatcher and the credit watch stopped; Tonk: 8 bookings retracted, machine idle. Box record end section.
- Then: commit, final PR comment on #527, "cf-513ba has no job" to the orchestrator. The orchestrator destroys the box by hand.
