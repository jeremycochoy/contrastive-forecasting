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

## State at 13:50 UTC

- READY 13:29:19 (copy 925 GB; HTTP mode from 12:57). Smoke tests 13:29-13:31: 17 PASS; rows 6 (GRU) and 10 (dropout 0.1) FAIL: CUDA out
  of memory at batch 64 (orchestrator told 13:3x: not started). SMOKE_DONE has the 17 rows.
- Trainers (claims cf-513ax): row 0 GPU 0, 1 GPU 1, 2 GPU 2, 3 GPU 3, 4 GPU 4, 8 GPU 5, 9 GPU 6, 11 GPU 7. 2.8-3.0 steps/s (row 9: 2.08),
  80k near 21:10-21:30 (row 9 near 00:15). 1k checks PASS. 4 starts (rows 3, 4, 8, 11) aborted first (ssh storm) and were started
  again by hand; jobs_ax.sh v2 (30 s between starts; abort = the last line of start_<run>.log) restarted with BUSY_INIT
  (logs/jobs_ax_cmd.txt). watch_ax_<row>.log and end_copy_<run>.log for each of the 8 runs (from the first start).
- cf-513ba (copied from cf-513ax) runs rows 12, 13, 16, 17, 18, C4, C5, C6. Open: C7 (cf-513az, READY near 14:00-14:30). cf-513az and
  cf-513ba use copies of my scripts: send them one line at each fix.
- Records: commit 79859c1f (scripts/box_ax, results/boxes_2026-12-22/box_record_cf-513ax.txt, logs_cf-513ax/). PR comment 7953263143
  (logs/pr_comment_start.md). Each stop that cf-513ax scores: `bash stop_commit_ax.sh <row> <k> f2c21236`, PR comment, one line to
  the orchestrator (3 scores + credit).
- Tonk: machine running, 8 bookings running with the trainer PIDs (tonk_bookings.txt).

## 14:10 UTC: [BN] heads join the queue; v3

- The orchestrator (13:5x UTC): 3 more head jobs of the shared queue: [BN] = timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
  (blue with the sphere, no representation pair, trained on cf-513av, code f2c21236; saves <BN>_r2_<k>k in S3) at 20k, 40k, 80k. Each:
  head + 3 scores with the HEAD_FLAGS of [E+Lrep]; records in the run folder of [BN], compared with blue with the sphere.
- extra_heads_ax.tsv (id BN), lib_ax.sh (run_of/row_of/stops_of/extra_ids), jobs_ax_v3.sh (PID see pgrep; logs/jobs_ax_cmd.txt):
  an extra run takes heads only, its run folder on the box = box_train/<run> with MAX_HEADS=8. ax_stop_table.py and stop_commit_ax.sh
  take the id BN. cf-513az and cf-513ba told.
- sshd of the box: MaxStartups 100:30:200, MaxSessions 100 (/etc/ssh/sshd_config.d/cf513.conf, the tip of cf-513az), HUP 13:5x.
- cf-513az pulls /workspace/gift from cf-513ax over the internet (key "cf-513az-copy-from-ax"; do not kill its rsync). Watch the
  trainer rates (2.8-2.95 steps/s, row 9 2.07 at 14:1x) and tell cf-513az if they fall.

## 15:34 UTC: the new stop rule (the orchestrator)

- "a slow rise of the loss gives a message only, with no automatic stop [...] The automatic stops stay for NaN, inf and EMERGENCY. If a
  row passes +25 % over its lowest 1k block, send me one line with its loss terms."
- watch_ax.sh v2 (the 8 old watchers stopped by PID; credit_watch_ax.sh PID 3686703 also matches "watch_ax.sh": keep it): NaN/inf
  ALARM and EMERGENCY -> stop after the next save; "loss grows" -> event NOTE only; loss_up_ax.py -> event LOSS UP at each new +25 %
  level (logs/loss_up_<run>.level). Send each LOSS UP line (with its terms) to the orchestrator.
- Waiter: heartbeat2_ax.sh (also LOSS UP and NOTE). cf-513az and cf-513ba told.
- 15:3x levels: rows 0 +9.2 %, 1 +5.9 %, 2 +8.4 %, 3 +6.8 %, 4 +0.4 %, 8 +12.6 %, 9 +6.1 %, 11 +15.3 %. Credit 322.58 USD at 15:27.
- 15:5x: heartbeat2_ax.sh had an unescaped "(" in its grep -E key (rc 2: it woke only at MAX; found by cf-513ba). Use heartbeat3_ax.sh. No event was missed (events.log had no new line).
- 17:xx: the 10k stop of my row 2 is complete on cf-513az (0.8461/0.5770, 0.8467/0.5770, 0.9125/0.6203; commit ee8717c0, stop_10k.md by cf-513az). Rows 0, 1, 3, 4, 8, 9 10k: cf-513az too.
- 17:5x: row 11 (--ema-tau 0): l_align 0.683 (20k) -> 0.461 (30k) -> 0.259 (40k), loss 50.2 -> 31.1; sigreg_e 5.7, sigreg_h 1.85 (row 0: l_align 0.74, sigreg_h 0.14). A fall, not a rise: no rule event; tell the orchestrator with the next event line.
- 18:0x: my row 1 10k stop complete on cf-513az: 0.8333/0.5674, 0.8354/0.5674, 0.9044/0.6106 (better than [E+Lrep] beyond noise at 32,768 and 8,192; commit d7298997).
- 18:1x: my row 0 (seed 2) 10k stop complete on cf-513az: 0.8597/0.5797, 0.8608/0.5798, 0.9202/0.6202 (within noise of [E+Lrep]; commit 23272887).
- 18:2x: my row 3 (no mixup) 10k stop complete on cf-513az: 0.8513/0.5756, 0.8535/0.5766, 0.9212/0.6231 (within noise; commit 2c7f2fa0).
- 18:3x: my row 4 (EWMA norm) 10k stop complete on cf-513az: 0.9071/0.6375, 0.9070/0.6368, 0.9397/0.6548 (worse than [E+Lrep] beyond noise at the 3 contexts; commit 992583af).
- 18:4x: my row 8 (no conv) 10k stop complete on cf-513az: 0.8413/0.5699, 0.8432/0.5691, 0.9001/0.6088 (GM-CRPS better beyond noise at 32,768 and 8,192; commit 717d5e54).
- 18:5x: my row 9 (DropKey 0.1) 10k stop complete on cf-513az: 0.8338/0.5707, 0.8345/0.5702, 0.8977/0.6079 (better beyond noise at 32,768 and 8,192; commit 60c92bb0). The 10k stops of rows 0-4, 8, 9 are done (cf-513az).

## 18:44 UTC: the low-priority SC heads; v4

- The orchestrator (18:3x UTC): 9 low-priority head jobs, the LAST of the queue (only when no other job is open): [SC64] 20k, 40k,
  60k, 80k (10k by cf-513aw) and [SC128b] 10k-80k; code f2c21236, the HEAD_FLAGS of [E+Lrep]; a small head peaks near 25 GB.
- extra_heads_ax.tsv: 6th column normal/low (BN normal; SC64, SC128b low). lib_ax.sh prio_of. jobs_ax_v4.sh (PID see pgrep;
  logs/jobs_ax_cmd.txt): stops 10 20 40 60 80 with stops_of per run; step 4 = low heads after the trainers; an extra run folder gets
  HEAD_FLAGS of [E+Lrep], HEAD_LOOKAHEAD= and MAX_HEADS=8 (the SC run.env on elisa reads the Hub stream). cf-513az, cf-513ba told.
- A stop of an SC run that cf-513ax scores: the owner is the cf-513aw runner ([bcb73a]); its stop table aw_stop_table.py (box_aw)
  compares with [S64]/[S128] and blue with the sphere. Write the record with it and tell the owner.

## 18:50 UTC: the head order of the orchestrator (the credit may end first); v5

- "Free GPUs take: the 10k heads, then the 40k heads, then the 80k heads, then the 20k heads; then the [SC64]/[SC128b] heads last.
  Apply this to the ablation rows and to [BN]. Keep a running head." jobs_ax_v5.sh: STOPS="10 40 80 20 60" (the loop order of
  steps 1, 2, 4; the SC 60k heads at the very end). Running since 18:50:21 with BUSY_INIT (logs/jobs_ax_cmd.txt). The first v5 start
  crashed at 18:50:04 (an inline comment hid LABS/SHA/WIN; fixed). Orchestrator, cf-513az and cf-513ba told.
- Credit 235.59 USD at 18:48, about 26 USD/h for the account: under 40 USD near 02:20 UTC (the orchestrator told at 18:49).
- 20:1x: PR #523 merged into experiments (merge 2edcbec4). Commits stay on feature/contrastive-forecasting-513-sigrege01 (fetch, rebase). The orchestrator opens a new PR for the new commits: PR comments go there (gh pr list --head feature/contrastive-forecasting-513-sigrege01).

## 20:38 UTC: the queue change by money (the orchestrator, 20:40 UTC); v6

- Cancelled (27 claim folders "cancelled by the orchestrator"): all 20k heads (rows, C4-C7, [BN]) and the SC64/SC128b heads at 10k-60k.
  Open: the 10k, 40k, 80k heads, then the 80k heads of SC64/SC128b. Row 6 (GRU) trains on cf-513bb; its heads only if the peak fits
  32 GB. Row 10 waits (no money). "When your box has no job left, tell me at once."
- jobs_ax_v6.sh (HEAD_SKIP="6 10": no head of rows 6 and 10 on this box), running since 20:37:58 with BUSY_INIT (logs/jobs_ax_cmd.txt).
- At the event NO JOB (10 min idle): send "cf-513ax has no job" to the orchestrator at once (before: final checks, Tonk retract, box
  record, PR comment).
- 20:4x: the orchestrator agrees: no row 6 head yet. cf-513av measures the peak of a row 6 head at its 10k save (near 23:30 UTC); the orchestrator tells all runners if it fits under 30,000 MiB. Then restart v6 with HEAD_SKIP="10".
- 20:5x: my row 11 (no EMA) 10k stop complete on cf-513az: 1.2694/0.8600, 1.2449/0.8480, 1.2876/0.8720 (much worse: GM-MASE +0.42 at 32,768; commit fc90578e). cf-513az and cf-513ba run v6 (HEAD_SKIP 6 10).

## 21:01 UTC: the orders of the user of 21:05 UTC (via the orchestrator); v7

- Credit 284 USD (the orchestrator). The 27 cancelled heads are back (their claim folders are gone). Order: 10k, 40k, 80k, 20k heads
  of the rows (and [BN]); then [SC64]/[SC128b], LOW_STOPS 80 60 40 20 10 («we do all the heads planed», «start by the last 80k head»).
- Drain by price: cf-513az (DRAIN_BELOW 16), then cf-513ba (8), cf-513ax last (0: claims until no job is open). Rows 6 and 10: heads
  only when the orchestrator says they fit 32 GB (HEAD_SKIP "6 10").
- jobs_ax_v7.sh running since 21:01:01 (DRAIN_BELOW=0, HEAD_SKIP 6 10; logs/jobs_ax_cmd.txt). cf-513az and cf-513ba told (v7 + their
  DRAIN_BELOW).

## State at 21:30 UTC: 7 trainers ended, 7 heads

- Rows 0, 1, 2, 3, 4, 8, 11 ended at 80k (21:08-21:27), each 80k pair and the _final files in S3 (RUN END IN S3). Row 9 trains on GPU 6
  (80k near 00:15).
- Heads (v7): GPU 1 row 2 40k, GPU 4 row 8 40k, GPU 2 row 17 40k, GPU 5 row 18 40k, GPU 7 C6 40k, GPU 0 C7 40k, GPU 3 [BN] 40k.
  2.05-2.29 steps/s, peak 28.7-28.8 GB (15k steps: about 1.9 h). Tonk: 7 bookings "heads and scores".
- At each STOP COMPLETE: `bash stop_commit_ax.sh <row|BN> <k> f2c21236` (it now starts from origin/<branch>: other boxes write the same
  run folders), PR comment (the new PR of the orchestrator; #523 is merged), one line to the orchestrator (3 scores + credit), one
  line to the owner: rows 17, 18, C4-C6, 12, 13, 16 -> cf-513ba [e926b4]; C7 -> cf-513az [f7f73f]; [BN] -> cf-513av [a4b44e];
  rows 0-4, 8, 9, 11 -> mine.
- 21:3x: cf-513ba runs the 10k heads of C5, C6 and the 40k heads of rows 3, 11 (mine), 12, 13, 16, C5; it tells the owner at each end (rows 3 and 11 40k: I get its line).
- 22:3x: the new PR for the branch is #527 (https://github.com/jeremycochoy/contrastive-forecasting/pull/527): post the stop comments there (#523 is merged).

## 23:45 UTC: the first stops of cf-513ax; record_loop_ax.sh

- The 7 heads of 40k (rows 2, 8, 17, 18, C6, C7, [BN]) ended 23:05-23:29, each head final in S3. Their 21 scores run (step 1).
- Row 8 40k STOP COMPLETE 23:44: 0.8017/0.5542, 0.8093/0.5602, 0.8743/0.6029 (within noise of [E+Lrep] 40k). Records 4c80408e.
- record_loop_ax.sh (logs/record_loop_ax.log, logs/recorded.txt): stop_commit_ax.sh for each new STOP COMPLETE, one after the other;
  events RECORDED / RECORD FAILED / RECORD MANUAL (SC runs: write with aw_stop_table.py of box_aw by hand). Then: one line to the
  orchestrator and to the owner, and one PR comment on #527 for each wave of stops. Waiter: heartbeat4_ax.sh with KEY (RECORDED ...).
- 23:5x: my row 3 (no mixup) 40k stop complete on cf-513ba: 0.7972/0.5516, 0.8048/0.5585, 0.8731/0.5956 (within noise 6 of 6; commit 80259308).

## 23:52 UTC: row 10 heads (code df669ea0); v8 and record_loop2

- The orchestrator (23:55 UTC): the row 10 (dropout) heads fit 32 GB (26,138 MiB reserved): normal heads, order 10/40/80/20, code
  df669ea0 for head and scores (saves: 10k now, 20k ~00:30, 40k ~02:20, 80k ~06:25). Row 6 (GRU) heads need > 52 GB: never.
- code_df669ea0 on the box (copy_code_tar_ax.sh from runner/box_av/code_df669ea0, tree 72f8022e MATCH, logs/code_df669ea0_cf-513ax.log).
- jobs_ax_v8.sh (HEAD_SKIP "6", SSHA per run: row 10 = df669ea0 with the elisa folder of cf-513bc, row 6 = 3f352926 but skipped).
  BUSY_INIT at 23:52 = 7 scores + row 9 trainer (logs/jobs_ax_cmd.txt). record_loop2_ax.sh: the score code of each run (box_train
  score.env). Row 2 40k recorded edc31fb0 (GM-MASE worse beyond noise at 32,768 and 8,192).
- A restart of the dispatcher: BUSY_INIT must list each running score and head (nvidia-smi compute apps -> cwd of the PID).
- 00:0x: my row 0 (seed 2) 40k stop complete on cf-513az: 0.8037/0.5617, 0.8088/0.5656, 0.8608/0.5965 (GM-CRPS +0.014, +0.013 over [E+Lrep] at 32,768, 8,192: beyond the noise threshold between 2 seeds; commit c6e87bd1).
- 00:0x: my row 11 (no EMA) 40k stop complete on cf-513ba: 1.7928/1.2083, 1.6874/1.1469, 1.5684/1.0603 (worse 6 of 6; worse than its 10k 1.2694/0.8600; commit ea6bf37f).
- 00:1x: my row 1 (no ARMA) 40k stop complete on cf-513az: 0.7857/0.5398, 0.7938/0.5441, 0.8574/0.5848 (within noise at 32,768 and 8,192; GM-CRPS better at 1,024; commit 605e3b83).

## 00:05 UTC 2026-12-23: the 2 appendix heads (the user, via the orchestrator); v9

- On the frozen 80k save of [E+Lrep]: (1) resblock30k: --head resblock --steps 30000; (2) linear15k: --head linear --steps 15000; both
  the HEAD_FLAGS of [E+Lrep] with --schedule linear, code f2c21236. Claims ablation_claims/<EL>_80k_resblock30k and _80k_linear15k.
  Own folders heads_<variant>/ and run names <EL>_80k_<variant> (the old 80k head stays). Score at 32,768 only (--decode timestral,
  univariate, 97 configs) -> $CF/<EL>/results_box/score_<EL>_80k_<variant>_ts_f2c21236.txt. Head final + optimizer -> S3
  <EL>/heads_<variant>/. Logs -> $CF/<EL>/logs_box_cf-513ax_80k_<variant>/. One line to the orchestrator at each start (rate, peak)
  and end (2 score paths, 2 S3 paths, params line of the linear head).
- special_box.sh (box side), special_head_ax.sh (elisa side; logs/special_<variant>.log, .done), jobs_ax_v9.sh step 0 (PID see pgrep).
- 00:1x: my row 4 (EWMA) 40k stop complete on cf-513az: 0.8885/0.6283, 0.8886/0.6289, 0.9259/0.6506 (worse beyond noise at the 3 contexts, GM-MASE +0.10 at 32,768; commit 0887519d).
- 00:1x: my row 9 (DropKey) 40k stop complete on cf-513az: 0.8010/0.5502, 0.8084/0.5545, 0.8733/0.5964 (within noise at the 3 contexts; commit 65b947b4).

## 00:21 UTC: the SC 80k heads first (the orchestrator, 00:25 UTC); v10; an overlap of 2 dispatchers

- jobs_ax_v10.sh: PRIO_HEADS="SC64:80 SC128b:80" at step 0b (after the specials, before all other jobs). Running: main PID in
  logs/jobs_ax.pid (96037). STOP A DISPATCHER ONLY BY THAT PID: pgrep -f "^bash jobs_ax_vN.sh$" also matches the HEAD START watcher
  subshells (same command line); at 00:20 a kill with 3 PIDs failed and v9 ran beside v10 for about 1 min.
- The overlap: v9 started the C7 80k head on GPU 4 beside the SC64 80k head of v10: stopped by PID after 40 s (box PIDs 585346,
  585924, 585932, 585933, 585344), its partial files in <C7>/logs/killed_80k_overlap/ on the box, its puller (100667) and watcher
  (100668) stopped, its claim released. v9 also claimed [BN] 80k (never started): released. The orchestrator was told.
- busy_now_ax.py: BUSY_INIT from the GPU processes of the box (scores, heads, specials, trainers) and the recent dispatcher lines.
- GPUs at 00:23: 0 linear15k, 1 [BN] 40k score, 2 C7 40k score, 3 C4 80k head, 4 SC64 80k head, 5 resblock30k, 6 SC128b 80k head,
  7 C6 80k head. Row 9 ended at 80k (00:19, in S3).
- 00:3x: SC64 80k try 1 out of memory (the overlap), try 2 runs (files _80k_resblock_r2_*). C6 40k record failed at the lint (busy_now_ax.py docstring semicolons), fixed, recorded 77f5423e. linear15k: 1.43 steps/s, peak 18,082 MiB, ends ~03:05. resblock30k ends ~04:00.
- 00:4x: my row 0 (seed 2) 80k stop complete on cf-513az: 0.7956/0.5509, 0.8034/0.5571, 0.8500/0.5850 (worse than seed 1 beyond the noise threshold at 32,768 and 8,192: GM-MASE +0.024; commit ec36c5e9). The seed spread exceeds the eval noise threshold.
- 00:5x: [BN] 40k recorded cd4dd480 (the first try failed: commit_ax.sh added only the rows' results folders; fixed: + extra_ids). The first wave (40k of rows 2, 8, 17, 18, C6, C7, [BN]) recorded; PR comment 7973726991 on #527 (logs/pr_comment_wave1.md). The cf-513av runner address: 'experiment: ...issues/513 [parent: orchestrate-contrastive-forecasting-513] [a4b44e]'.
- 01:2x: SC64 80k head 00:22-00:58 (try 2), SC128b 80k head ended 01:12. SC64 80k recorded by hand with record_sc_ax.sh (60833dc6:
  the stop table of cf-513aw + a line "head and scores on cf-513ax"; worse than [S64] beyond noise at 32,768 and 8,192).
  record_loop3_ax.sh (PID see pgrep, one process) calls record_sc_ax.sh for SC64/SC128b stops. The cf-513aw runner is gone (not in
  the agent list): tell the orchestrator only. GPU 1 took the row 1 20k head (00:42): the 10k/40k/80k heads were all claimed.
- 01:3x: SC128b 80k recorded by record_loop3 (1f0a8ccc): worse than [S128] beyond noise at the 3 contexts (GM-MASE +0.050 at 32,768). GPU 4 took the row 2 20k head (01:34). Credit 261.15 USD (01:29).

## 01:58 UTC: blue seed 2 and the 9+9 run (the orchestrator, 01:55 UTC); v11, record_loop4

- Row C0 in rows_ax.tsv = blue seed 2 (_abC0_seed2, BS, --seed 2; trainer on cf-513be, code f2c21236): its heads are paper jobs.
- L9 in extra_heads_ax.tsv = timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k (9+9 layers, muP,
  code df669ea0, stops 10 20 40 80 130, saves _r2_<k>k, low priority, stop tables against [E+Lrep]).
- jobs_ax_v11.sh: STOPS 10 40 80 20 60 130; LOW_STOPS 10 20 40 60 80 130 (lowest step first); main PID in logs/jobs_ax.pid (1424019).
  record_loop4_ax.sh: record_sc_ax.sh only for SC64/SC128b. ax_stop_table.py STOPS (10, 20, 40, 60, 80, 130).
- GPUs at 01:58: 0 linear15k, 1 row 1 20k, 2 [BN] 80k, 3 C4 80k, 4 row 2 20k, 5 resblock30k, 6 row 3 20k, 7 C6 80k.
- 02:1x: my row 1 (no ARMA) 80k stop complete on cf-513ba: 0.7768/0.5394, 0.7848/0.5452, 0.8486/0.5856 (within noise 6 of 6; commit a312538b).
- 02:3x: my row 2 (no crossfade) 80k stop complete on cf-513ba: 0.7863/0.5419, 0.7936/0.5472, 0.8559/0.5863 (within noise 6 of 6; commit a0bb0b8a).
- 02:4x: my row 3 (no mixup) 80k stop complete on cf-513ba: 0.8090/0.5585, 0.8169/0.5640, 0.8643/0.5933 (worse beyond noise in 4 of 6: 32,768 and 8,192; commit 3456f485).
- 02:5x: my row 4 (EWMA) 80k stop complete on cf-513az: 0.8831/0.6241, 0.8853/0.6265, 0.9132/0.6397 (worse at the 3 contexts, GM-MASE +0.11 at 32,768; commit e5086860).
- 03:0x: my row 11 (no EMA) 80k stop complete on cf-513ba: 1.7475/1.1749, 1.6737/1.1337, 1.5641/1.0555 (worse 6 of 6; commit 23fed3e9).
- 03:1x: my row 9 (DropKey) 80k stop complete on cf-513ba: 0.7917/0.5407, 0.8008/0.5477, 0.8573/0.5859 (worse beyond noise in 2 of 6, within in 4; commit 2e70ce3b).
- 03:1x: the drain refinement of the orchestrator (a draining box still claims a job that ends before its last running job): no change on cf-513ax (DRAIN_BELOW 0, it drains last). cf-513az/ba told that v11 has only the plain latch (a simple fill rule suggested). C6 80k recorded 61611f88 (within noise 6 of 6).
- 03:2x: cf-513ba runs jobs_ba_v12.sh (v11 + the fill rule: job lengths 9,000 s, SC 3,600 s, L9 18,000 s; running head end = ETA + 2,400 s). Note: after a kill of a main, its subshells get parent 1; only the pid file marks the main.
- 03:3x: my row 0 (seed 2) 20k stop complete on cf-513az: 0.8142/0.5530, 0.8192/0.5564, 0.8776/0.5957 (within noise; commit 5fd594a1). Row 0: all 4 stops (10k, 20k, 40k, 80k) done on cf-513az.
- 03:51: SPECIAL END linear15k: 0.9791/0.6811 at 32,768 (resblock 15k: 0.7717/0.5336); score file on elisa (98 lines), S3 final + optimizer (heads_linear15k/), logs logs_box_cf-513ax_80k_linear15k/. The orchestrator told with the paths and the params line.
- 04:0x: no paper job open; 5 low open (SC64 40k/60k, SC128b 20k/40k/60k). cf-513ax runs SC64 10k+20k, SC128b 10k, L9 10k (1.63 steps/s, 28,870 MiB), rows 17/C5 20k, resblock30k. Row 2 20k recorded 398014dd. Coming paper saves: C0 40k ~04:30, row 10 80k ~06:25, C0 80k later. Credit 186.46 USD 03:59.

## 04:1x UTC: the end of the 5090 queue (the orchestrator, 04:10 UTC); v12; the end procedure

- jobs_ax_v12.sh (PID in logs/jobs_ax.pid): SKIP_JOBS "10:80 C0:80" (their own boxes cf-513bc, cf-513be run them; no claim folder
  from us), NO JOB after 2 min. C0 40k may still come here. L9 later stops come only while the box runs jobs.
- The 8 trainer pullers have stop files (each run complete in S3: every 5k save, the 10/20/40/80 optimizer files, the finals).
- END PROCEDURE (at the event NO JOB): (1) python3 final_check_ax.py (rnd venv) must PASS (all claimed jobs in S3 and on elisa,
  no puller of cf-513ax); (2) send "cf-513ax has no job" to the orchestrator at once; (3) stop the dispatcher (pid file), the record
  loop (STOP_RECORD_LOOP), the credit watch (STOP_CREDIT_WATCH); (4) Tonk: retract the 8 bookings, machine idle; (5) box record end
  lines + commit; (6) final PR comment on #527 («Agent ExperimentRunner ...»: directory, runs, headline numbers) and the same on stdout.
- 04:45: SPECIAL END resblock30k: 0.7717/0.5315 at 32,768 (15k: 0.7717/0.5336). Both appendix heads done: score files (98 lines), 4 S3 objects, logs; the orchestrator told with all paths. SC64 10k/20k and SC128b 10k heads done (in S3), their scores run.
- 05:0x: SC64 10k (550dbc42), SC64 20k (4a0a0164), SC128b 10k (a311ddb0) recorded by the loop. cf-513ax took C0 40k (GPU 0, 05:02). Credit 156.56 USD (04:59).
- 05:1x: my row 4 (EWMA) 20k stop complete on cf-513ba: 0.8982/0.6326, 0.8977/0.6321, 0.9307/0.6504 (worse 6 of 6; commit 66596ccf). Row 4: all 4 stops done.
- 05:3x: my row 8 (no conv) 20k stop complete on cf-513ba: 0.8191/0.5580, 0.8270/0.5625, 0.8828/0.6027 (worse beyond noise in 2 of 6; commit aa5cfabf).
- 05:5x: my row 11 (no EMA) 20k stop complete on cf-513az: 1.8004/1.2143, 1.7084/1.1554, 1.5718/1.0605 (GM-MASE +1.00 at 32,768; worse than its 10k; commit c73096ac). Row 11: all 4 stops done. The claims of cf-513ax: 36 (8 trainers, 26 heads, 2 appendix).
- 06:0x: my row 9 (DropKey) 20k stop complete on cf-513ba: 0.7981/0.5459, 0.8046/0.5518, 0.8765/0.5947 (within noise 6 of 6; commit 4725aff7). Rows 0-4, 8, 9, 11: all 4 stops of each done.
- 06:0x: C5 20k (e42afb7b, worse 6 of 6), SC128b 20k (3c5bdb3a), SC128b 40k (3cf4957f) recorded. SC128b 60k (the last open job) on GPU 5 from 06:02. Credit 127.12 USD (05:59).
- 06:1x: SC64 60k recorded (246f5ef1). My box claimed L9 20k (06:00, GPU 1, ends ~08:30 + scores ~09:00); the other jobs end ~07:20. Asked the orchestrator: keep, or stop + release (cf-513bd claimed L9 40k). Default: keep. GPUs 3, 4, 6, 7 idle (no open job).
- 06:11: the orchestrator chose (b): L9 20k stopped by PID (box 857640 857994 857998 857999 857638), partial files in <L9>/logs/killed_20k_release/, puller 3589237 stopped, claim released (cf-513bd takes it). jobs_ax_v12.sh restarted with HEAD_SKIP "6 L9" (PID file 3678134). Left: C0 40k (GPU 0), L9 10k (GPU 2), SC128b 60k (GPU 5); the end near 07:20.
- 06:1x: my row 8 (no conv) 80k stop complete on cf-513ba (02:41): 0.7859/0.5469, 0.7951/0.5550, 0.8693/0.6003 (worse beyond noise in 3 of 6; commit e389d1d5). All 32 stops of my 8 rows are recorded.
