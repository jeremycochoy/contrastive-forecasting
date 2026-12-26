# Runner notes: cf-513az in the shared ablation queue (cf#513, PR #523)

Brief: /home/jupyter/cf_runs/cf-513/orchestrator/run_ablation_brief.md (101 lines). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#513` ([191b4e]), one line at each event, with the credit.
This runner: `experiment: .../issues/513 [f7f73f]`. Write no report (the goal of the user).
Other runners of the queue: cf-513ax = [17c306] (uds:/run/user/1000/cc-socks/3645925.sock, the author of the toolset),
cf-513ba = [e926b4] (uds:/run/user/1000/cc-socks/3646339.sock).

## Box

- cf-513az = vast 67321922, 8x RTX 5090 32,607 MiB, Ontario, 5.6547 USD/h, driver 580.159.03, torch 2.9.1+cu130, 230 CPUs
  (cpu.max), 282 GB RAM, disk 1,300 GB. ssh -p 22789 root@173.33.226.238.
- 12:33 first_steps_az.sh: key, first check, the agent token (cf-482/secrets/hf_token_agent.txt) in /root/.cf513_hf_token.
- 12:35 setup_az.sh end (gcc, GIFT-Eval md5 match, check folder). 12:33 code_f2c21236 MATCH 867b1101.
- 12:40 GPU tests f2c21236 on GPU 0-7: 102 + 12 + 31 passed each.
- Copy: 12:45 copy_at_az.sh (after the cf-513av copy end) -> copy_gift.sh (Xet): 272 MB/s, then 0-25 MB/s from 12:47 (TCP time-outs
  to the CDN). 12:54 copy_gift_http.sh (HF_HUB_DISABLE_XET=1, 16 workers): 290 MB/s. Log on the box /workspace/logs/copy_gift.log
  (the Xet log: copy_gift_xet.log). ready_az.sh: check_local_copy.py --sha256 + head stream md5 -> logs/READY_cf-513az.
- Tonk: tonk_bookings.txt (machine cf-513az state setup, 8 GPU bookings 30,000 MiB). Credit: credit_watch_az.sh (each 10 min,
  event under 40 USD).

## Toolset (the box_ax toolset of [17c306], box/port/label/folder changed only, as cf-513ba)

- lib_az.sh, rows_az.tsv, make_run_az.sh <row> <GPU> <dest>, staged/ (the 19 staged run folders, GPU 0), args_check_az.py
  (logs/args_check_az.txt: PASS, 0 rows fail), smoke_az.sh + smoke_box.sh + smoke_az.py (at READY: all rows on the 8 GPUs ->
  logs/SMOKE_DONE = the rows that pass), jobs_az.sh (the shared-queue dispatcher: heads of the saves in S3 lowest step first,
  then the trainers in the order of the tables; claims "cf-513az <GPU> <UTC time>"), start_az.sh, watch_az.sh (stop rule),
  end_copy_az.sh, az_stop_table.py + record_az.sh + commit_az.sh + stop_commit_az.sh (records in the worktree runner/wt_box_az,
  detached), heartbeat_az.sh <N> [MAX] (the waiter).
- My own extra check: rows_az.py (logs/args_check_rows_az.txt: PASS 19 of 19; rows_flags_az.tsv = the staged FLAGS).
- own_unused/: my first versions of make_run/start/smoke (not used).
- head_sampler.sh copied to /workspace/cf513/ on the box (jobs_az.sh needs it there).

## Rules to keep

- Never edit a running script (jobs_az.sh, smoke_az.sh): copy, then restart (jobs_az.sh with BUSY_INIT from the claims).
- Each stop: `bash stop_commit_az.sh <row> <k> f2c21236`, PR comment on #523, one line to the orchestrator (3 scores + credit);
  a stop of another box's run: one line to its runner too.
- The end: "cf-513az has no job" to the orchestrator; Tonk retract; do not destroy the box.

## State at 14:15 UTC

- Copy: the route of this host to the Hub CDN (and to cf-513ax) stalls about 6 min at a time (GitHub stays fast). copy_gift_http_v2.sh
  (30 tries) since 13:21; 412 of 925 GB at 14:13, mean 67 MB/s; READY near 16:35. Orchestrator (14:1x): keep the box, no stream
  trainer beside the copy; at READY: C7 and the heads in the queue order; one line at READY.
- ready_az.sh v2: up to 3 tries of check_local_copy.py when it gives no verdict (a stall at its Hub listing).
- sshd of the box: MaxStartups 100:30:200, MaxSessions 100 (/etc/ssh/sshd_config.d/cf513.conf).
- Queue: cf-513ax rows 0 1 2 3 4 8 9 11; cf-513ba rows 12 13 16 17 18 C4 C5 C6; rows 6 and 10 out (OOM at batch 64 on 32 GB);
  C7 open. Extra head jobs: [BN] 20k, 40k, 80k (extra_heads_az.tsv; records to the run folder of [BN], against blue with the sphere).
- Dispatcher: jobs_az_v3.sh (ax v3, PID see pgrep). Smoke: smoke_az_v2.sh (only the rows with no claim at READY).

## State at 15:20 UTC

- READY 15:06 (copy end 15:03, check PASS 6,370 files). Smoke v2 at READY: C7 PASS; rows 6, 10 FAIL (OOM) again.
- C7 = timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC7_emaconst on GPU 7, started by hand first
  (claim 15:08:59, the steps of start_trainer), trainer PID 55364: 2.82 steps/s, data wait 2 %, peak 23,794 MiB, 1k check PASS,
  80k near 23:00. watch_az.sh (logs/watch_az_C7.log) and end_copy_az.sh run.
- Dispatcher: jobs_az_v3.sh with BUSY_INIT 7=trainer:<C7> (logs/jobs_az_cmd.txt). GPUs 0-6: the 10k heads of rows 0 1 2 3 4 8 9
  (about 2 steps/s, ends near 17:20), then their 3 scores.
- Records: start_record_az.sh (C7 start record), box record + logs_cf-513az/ in wt_box_az; commit 9b067120; PR comment 7956380940.
- Waiter: heartbeat_az_quiet.sh <N> [MAX] (wakes on HEAD END, STOP COMPLETE, failures, alarms, credit, NO JOB).
- At each STOP COMPLETE: `bash stop_commit_az.sh <row|BN> <k> f2c21236`, PR comment, one line to the orchestrator (3 scores +
  credit), one line to the runner of the run (cf-513ax rows 0 1 2 3 4 8 9 11; cf-513ba rows 12 13 16 17 18 C4 C5 C6; [BN]: cf-513av).

## State at 18:35 UTC

- Stop rule of the orchestrator (15:3x): a slow loss rise = message only (watch_az.sh v2 = ax v2, loss_up_az.py); stops only for NaN,
  inf, EMERGENCY; a row over +25 % of its lowest 1k block: one line with its loss terms (event LOSS UP).
- stops_auto_az.sh: stop_commit_az.sh for each new STOP COMPLETE (event STOP RECORDED with the commit). stop_line_az.sh <row> <k>:
  one summary line. Waiter: heartbeat_az_quiet4.sh <N> 3000 (wakes on STOP RECORDED, LOSS UP, NOTE, failures).
- Done on cf-513az: the 10k stops of rows 0 1 2 3 4 8 9 (commits ee8717c0 d7298997 23272887 2c7f2fa0 992583af 717d5e54 60c92bb0),
  PR comment 7962880512 (the 7 stops). Next: the 10k heads of rows 11 12 13 16 ... in the queue order.
- A head: about 2 h (2.0-2.2 steps/s); scores: ts about 40 min, ts_c8192 about 12 min, ts_c1024 about 9 min.
- Credit 245.32 USD at 18:25; about 26 USD/h for all boxes (40 USD near 02:30; the orchestrator knows).
- 18:53 UTC: dispatcher jobs_az_v5.sh (ax v5: head order 10k, 40k, 80k, 20k, then the low [SC64]/[SC128b] jobs; extra_heads_az.tsv has 6 columns) with BUSY_INIT from the GPU processes (logs/jobs_az_cmd.txt). To restart: list the GPU processes of the box (head/score/trainer per GPU) as BUSY_INIT.
- 20:45 UTC: queue change of the orchestrator (20:40): the 20k heads and the small heads at 10k-60k cancelled (claim folders); open: 10k, 40k, 80k heads, then the 80k heads of the 2 small models; row 6 trains on cf-513bb, row 10 waits. Dispatcher jobs_az_v6.sh (HEAD_SKIP 6 10). PR #523 merged (2edcbec4): records stay on the same branch; the orchestrator opens a new PR.
- 21:08 UTC: the orders of 21:05 (the 27 heads back; small models last from 80k; cf-513az drains first: DRAIN_BELOW=16). Dispatcher jobs_az_v7.sh (DRAIN_BELOW=16 HEAD_SKIP="6 10"; restart with DRAINING=1 once the DRAIN event came). Waiter: heartbeat_az_quiet5.sh (adds DRAIN). At the end: Tonk retract, final records, "cf-513az has no job" to the orchestrator.
- 23:00 UTC: stop comments go to PR #527 (the new PR of the branch; #523 is merged).
- 23:55 UTC: row 10 heads (code df669ea0 on the box, MATCH 72f8022e): jobs_az_v8.sh (DRAIN_BELOW=16 HEAD_SKIP=6, score code per run), stops_auto_az_v2.sh (score code from box_train/<run>/score.env). BUSY_INIT regex: score folders <label>_<sha8>.
- To stop the dispatcher: kill only the main PID (logs/jobs_az.pid; its parent is PID 1); the HEAD START watcher subshells have the same command line.
- 00:3x UTC: the C7 40k stop was done on cf-513ax (commit a8905bd1, within noise of blue with the sphere).
- 02:09 UTC: jobs_az_v11.sh (ax v11 with SPECIALS empty; row C0 = blue seed 2 as a row; L9 = the 9+9 run, low; LOW_STOPS lowest first; main PID in logs/jobs_az.pid); stops_auto_az_v3.sh (SC64/SC128b by record_sc_az.sh). Restart: kill $(cat logs/jobs_az.pid) only.
- 03:16 UTC DRAIN. 03:18 GPU 4 claimed the C7 20k head (the fill refinement of the orchestrator; HOLD files for 1 min). 03:21 jobs_az_v12.sh (v11 + the fill rule: box_end, job_len, fits) with DRAINING=1 (main PID in logs/jobs_az.pid). The end: no job near 06:00; then the final check, Tonk retract, the token file deleted on the box, the box record end, a PR comment on #527, "cf-513az has no job".

## END (2026-12-23 06:56 UTC)
- 37 heads with 3 scores each, all recorded; final check PASS (logs/cf-513az_final_check.log); token deleted on the box; Tonk released; "cf-513az has no job" sent at 06:57. The box stays up: the orchestrator destroys it by hand.
