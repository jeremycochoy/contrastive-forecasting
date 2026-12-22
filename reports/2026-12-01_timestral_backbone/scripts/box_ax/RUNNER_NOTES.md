# Runner notes: run_ablation_brief.md, box cf-513ax (cf#513, PR #523)

Brief: /home/jupyter/cf_runs/cf-513/orchestrator/run_ablation_brief.md (101 lines). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#513` ([191b4e]), one line at each event, with the credit.
This runner: `experiment: .../issues/513 [17c306]`. The other ablation runners: cf-513ba [e926b4] (uds .../3646339.sock; it copies
/workspace/gift from cf-513ax over the local network, its key "cf-513ba-local-copy" is in /root/.ssh/authorized_keys of cf-513ax:
do not kill its "rsync --server --sender"), cf-513az [f7f73f] (probably). Write no report (the goal of the user).

## Box

- cf-513ax = vast 67321908, 8x RTX 5090 32,607 MiB, Ontario, 5.1214 USD/h, 240 CPUs (quota 230), 282 GB RAM, disk 1.3 TB,
  torch 2.9.1+cu130, numpy 2.3.4. ssh -p 30302 root@76.71.90.228.
- Hub token: the other account (/home/jupyter/contrastive-forecasting/experiments/hf_token.txt) in /root/.cf513_hf_token (md5 same).
  Hub gate 467.8 MB/s (12:33). setup_ax.sh end 12:34:44. code_f2c21236 MATCH 12:36 (tree 867b1101). GPU tests on the 8 GPUs (12:41):
  102 + 12 + 31 passed each. copy_gift.sh (Xet) from 12:33:36 (925 GB in all), 755 MB/s at first, 130-180 MB/s from 12:50.
  12:57: Xet copy stopped by PID at 388 GB (log /workspace/logs/copy_gift_xet.log); copy_gift_http.sh of cf-513az (HF_HUB_DISABLE_XET=1,
  16 workers, same md5 as runner/box_az) from 12:57:03: 251-278 MB/s. ready_ax.sh writes logs/READY_cf-513ax.
- Tonk: tonk_bookings.txt (machine cf-513ax state setup; 8 GPU bookings of 30,000 MiB). Credit: credit_watch_ax.sh (logs/credit.log,
  each 10 min, event under 40 USD). 407.77 USD at 12:37.

## Runs (code f2c21236; rows_ax.tsv; make_run_ax.sh; staged/ = the 19 run folders with GPU 0, the source of the smoke tests)

- Row table rows_ax.tsv = the tables of the brief (15 L_align rows on [E+Lrep], 4 contrastive rows on blue with the sphere).
  Run name = reference + suffix. FLAGS = reference FLAGS with the change (an existing flag gets the new value in place; a new flag goes
  before --run-name; row 16 removes --rep-positive). run.env = reference run.env with the trainer GPU, STOPS 10 20 40 80, MAX_HEADS=8,
  NUMPY_MADVISE_HUGEPAGE=0 (blue sphere has it; [E+Lrep] gets it: the memory advice of numpy only).
- args_check_ax.py (logs/args_check_ax.txt): PASS for all 19 rows. Derived keys: row 10 compile true -> false (parse_args: no compile
  with dropout); row 16 rep_positive constant -> pair (default; L_rep weight 0).
- Smoke test (smoke_ax.sh + smoke_box.sh + smoke_ax.py): at READY, the real FLAGS + --log-every 1 --save-dir /workspace/smoke/<run>,
  SIGTERM at 20 CSV rows (the real LR and EMA schedules). logs/smoke_ax.txt, logs/SMOKE_DONE (passing rows), event SMOKE TESTS.

## Jobs (jobs_ax.sh, the shared queue /home/jupyter/cf_runs/cf-513/ablation_claims/)

- Order of a free GPU: the scores of my done heads; the heads of the saves in S3 (lowest step first, table order); the trainers in
  table order (smoke PASS on this box). Trainer: make_run_ax.sh <row> <GPU> $CF/box_train (must equal staged/ but the GPU line),
  start_ax.sh (from start_ar.sh: model line and first batch = those of the smoke test; puller pull_box_v2.sh, keep-optimizer
  10,20,40,80; TRAINER START with rate, data wait, peak; the 1k check), watch_ax.sh (stop rule), end_copy_ax.sh.
- Head: run folder on the box (staged copy when the run trains on another box), the save from S3 if needed (seed_save_to_head_box.py),
  follow_heads.sh STOPS=<k>, pull_head_v4.sh (head final + optimizer to S3; then the 3 scores ts, ts_c8192, ts_c1024 to elisa,
  STOP COMPLETE). logs/HOLD_jobs, logs/HOLD_gpu<g>. Restart with BUSY_INIT (logs/jobs_ax_cmd.txt).
- Waiter: heartbeat_ax.sh <N> [MAX] (run in the background).
