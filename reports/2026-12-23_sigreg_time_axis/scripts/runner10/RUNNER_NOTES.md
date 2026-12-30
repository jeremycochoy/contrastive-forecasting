# Runner notes: RSphere λ=1/41 from its 80k save to 160k on cf-528-from80k (run_brief_from80k.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run10/run_brief_from80k.md (2026-12-29 14:5x UTC). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, each score, the cost).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| from80k | <run 3b>_from80k_seed2_d2z80k | c2d3a0da (git archive) | rsphere_from80k.env of ffa8c771 | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

<run 3b> = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.

The run: `run3b.env` with `--seed 2` and `--init-from` the 80k save of run 3b. `--init-from` gives a new AdamW, new rates (a new D2Z
of 80k steps) and a new stream. Step k of this run is step 80,000 + k of the training. The loss is that of run 3b: 40 x l_align +
sigreg_e + sigreg_t + sigreg_batch + sigreg_residual (POOLED_WEIGHT 4 x `--align-weight` 10). No local copy of GiftEvalPretrain:
the trainer and the heads read the Hub stream, with no token (HF_HUB_DISABLE_IMPLICIT_TOKEN=1). The scripts are those of runner8
with the names of runner10, and the changes below. The orchestrator (14:57 UTC): the limit of the cost is now 11.0 USD (the
offers cost 1.11 to 1.14 USD/h), and the head code stays unchanged.

## Before the box (elisa)

- The init file: <run 3b>_r4_80k.pth of s3://model.artifacts/manual/cf_runs/cf-528/<run 3b>/ckpt/ (the save of the scored 80k head
  of run 3b: 3sphere_cf-528e/heads/80k.done). S3: size 1,526,789, ETag b649455a6703638b43d93dcb418e2d2c. The download to
  runner10/init/: md5 b649455a = md5_record_3sphere.tsv of run 3b, and the same bytes as 3sphere_cf-528e/checkpoints/
  (logs/init_file_md5.txt).
- The code folder: /home/jupyter/cf_runs/cf-528/code_c2d3a0da of runner8 (tree md5 61cde1ab98b3b9901da7965522ccbd0e).
- Args check (args_check10.py = args_check8.py with ALLOWED for from80k, a save with no optimizer file, and train.check_init,
  logs/args_check_from80k_elisa.txt): PASS. Against run3b.env (logs/run3b_c2d3a0da.env = the file of HEAD), both read by c2d3a0da:
  only init_from (None to /workspace/init/<run 3b>_r4_80k.pth), run_name and seed (1 to 2) differ, 79 args equal. Part 2 (run3b.env
  with c2d3a0da against 33e5df3d): 76 keys in both codes, equal (the new flags of c2d3a0da as in runner8). Part 3: 369,611
  parameters, the arch_config of the init file = that of the model. Part 4: train.check_init (CPU, --compile false) accepts the
  init file. The first run of part 4 failed on a relative path of the file (the snippet changes its folder first): the fix gives
  the absolute path.

## Box

- offers10.py (logs/offers_first.txt at 14:59:26 UTC): 1 offer, 65896895 (host 220936, machine 90897, Maryland, 4,809 Mbps,
  reliability 0.9908), 1.1385 USD/h. A new search before the rent (logs/offers_before_rent.txt, 15:00:02 UTC): 65896895 was gone
  (runner9 rented at the same time), 1 offer: 60188315 (host 220936, machine 129810, Maryland, 5,497 Mbps, reliability 0.9984),
  1.0933 + disk 0.0185 = 1.1119 USD/h.
- The forecast before the rent: about 9.45 h (setup 0.4, trainer 2.86, 5 heads 5.76, the last scores 0.25, the end 0.15) x 1.1119
  = 10.5 USD (limit 11.0).
- cf-528-from80k = vast 68773330 (rent10.sh, logs/rent_cf-528-from80k.log): on demand (is_bid False, dph_total 1.11185), 1 x RTX
  5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs, a VM, the CPU of cf-528j), 62 GB RAM, disk 100 GB, driver 595.91.07, CUDA 13.2
  (logs/status_cf-528-from80k.txt). Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40019 root@131.226.219.24. Rented
  15:00:07 UTC, ssh at 15:01:10 UTC. Credit 40.28 USD at 14:59:54 UTC (logs/balance_before.txt), llm-rl-8-rl-generation at 0.4718
  USD/h on the account.
- First look (box/first_look.sh, logs/box_first_look_cf-528-from80k.txt): disk write 907 MB/s, read 428 MB/s, random 64 KB 2,262 IO/s.
- Tonk (logs/tonk_*_cf-528-from80k*.txt): machine cf-528-from80k did:key:z6Mk2Fj3cYhhEd6UXygpsBntsZpMGY6DGpDAbCZ2XEH3cNTK,
  gpu-booking GPU 0 did:key:z6Mk8ng33SanXAjq3HqKZEPxN9fmpWvnd2bbopdB2xXCAFcK. runner9 has the machine cf-528r9.

## Before the trainer (cf-528-from80k)

- setup_box10.sh (logs/setup_box10.log, 15:01 to 15:03 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches),
  setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_c2d3a0da
  61cde1ab... (the trainer and the heads), /workspace/code_33e5df3d 4045c5bf525f603d15093bdd087b6c3a (the scores): MATCH.
- The init file on the box (logs/init_file_md5.txt): /workspace/init/<run 3b>_r4_80k.pth, size 1,526,789, md5 b649455a (= S3 =
  elisa), 15:03:20 UTC.
- The stream test (box/measure10.sh = measure8.sh, logs/measure10.log, 15:03:57 to 15:05:50 UTC, CPU only, no token):
  1. stream_hash.py (md5 bcf7d7f4), 300 batches: **the 30 hashes = hash_box.txt of cf-528j**, 8.78 batches/s after batch 10, 21.9
     MB per batch.
  2. The stream path of the run folder (head_lookahead.py 256a4c1c): la_stream_hash.py 30 of 30 trainer batches = hash_box.txt of
     cf-528j, head_check7.py 20 of 20 head batches = head_hash_default.txt of cf-528j.
- GPU tests of the run tree (gpu_tests10.sh = gpu_tests8.sh, GPU 0, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/
  gpu_tests_c2d3a0da, 15:03:59 to 15:08:04 UTC, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed,
  test_lambda 14 passed (rc 0 each).
- Run folder (make_run10.sh, logs/make_run10_from80k.log, /home/jupyter/cf_runs/cf-528/box_run10/): the base is the run folder of
  runner8 (box_run8/<λ=1/100 run>/: its run.env and score.env = those of results/<λ=1/100 run>/, its 7 scripts = those of run
  3b). The 7 scripts, score.env, head_lookahead.py (256a4c1c) and train_lookahead.py (d70738ca): unchanged. run.env: RUN and FLAGS
  of rsphere_from80k.env of ffa8c771, STOPS 10 20 40 60 80, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/from80k. The FLAGS
  against those of runner8: no --lambda 0.01, --seed 2, --init-from, the run name. md5 of the folder on both sides:
  b9d6af45b316a43c27e97c54fc2b7cc5.
- The cost before the trainer (start10.sh, 15:12:48 UTC): so far 0.24 USD (0.21 h), the rest 9.05 h (trainer 2.89 h, 5 heads x
  1.15 h, the last scores 0.25 h, the end 0.15 h): **10.30 USD at the end** (limit 11.0). Credit 39.96 USD, 25.6 USD forecast at
  the end (logs/balance_before_trainer.txt).
- Args check on the box (logs/args_check_from80k_box.txt): PASS, the same lines as on elisa (check_init accepts the file).
- The queue (jobs10.py, jobs10.json): jobs8.py with the slots of jobs7_5heads.json of runner7 (slot 0 = GPU 0: the trainer, then
  the heads 80k, 60k, 40k, 20k, 10k, one at a time, slot 1 = a score-only slot on GPU 0: one score next to a head), no score gate,
  and one change: the cost guard gives the total at the end of the run (the heads left x the wall time of the newest done head, or
  15,000 steps at 3.78 steps/s + 0.05 h for the first head, the 3 scores of the last stop 0.25 h, the end 0.15 h). Limit 11.0 USD.
  Tests on elisa (test_jobs10/make_fake10.sh): case a (the trainer alone, the 5 heads in the order, at most one score next to a
  head, 15 of 15 scores, RUN END, QUEUE END), case b (limit 0: NO MORE HEADS, the files HOLD and heads_stopped, no queue end).

## Run

- 15:13:30 UTC: QUEUE START (jobs10.py PID 7661), then the file go. 15:14:25 UTC: **TRAINER START** (supervise.sh 7737, trainer PID
  7773, through train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_
  DEVICES=0, HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/from80k. "Hub token: no" (run.sh).
- The first CSV rows (logs/start_checks_from80k.txt): train.log has "starts at step 0 from the weights of /workspace/init/<run
  3b>_r4_80k.pth". Rows 1 to 5: loss = 40 x l_align + the 4 SIGReg terms, max relative gap 7.33e-08. **Step 1: l_align 0.2597
  (< 0.40), sigreg_e 2.198 (< 6)**, sigreg_t 4.258, sigreg_batch 11.956, sigreg_residual 13.486, loss 42.287.
- Rows 1 to 1,462 against the last 1,000 steps of run 3b (results/<run 3b>/<run 3b>_r4_losses.csv.gz): the mean l_align 0.256 to
  0.258 (run 3b 0.2558), sigreg_e 2.60 to 2.68 (2.60), sigreg_t 4.36 to 4.43 (4.40), sigreg_batch 9.61 to 10.20 (9.71),
  sigreg_residual 11.71 to 12.27 (11.92). No row is NaN or inf.
- 15:17 UTC: 7.9 to 8.3 steps/s (ETA 2.6 h), GPU 0 81 %, 6,822 MiB, 0 failed range reads.
- The puller (pull10.sh = pull8.sh): the 0k pair (15:18 UTC) and the 1k pair (15:19 UTC) on elisa and in S3 (md5 = box by ls and
  md5sum on both sides, S3 size and ETag = elisa).
- credit_heads10.sh (from 15:17:34 UTC on elisa): it reads the credit before each head (at the 80k save of the trainer, then at
  step 14,000 of each head), with one event CREDIT each time.
- head_saves10.sh started at 15:17:34 UTC and the runner stopped it by its PID: with no heads/checkpoints/ on the box, its rsync
  fails, and the script ends after 3 fails (30 min). A new start at the 80k head.
- start10r.sh and resume10.sh: for a stop of the box during the trainer (start10.sh with the changes of start8r.sh).
- Messages to the orchestrator: the box and its price (15:0x UTC), the trainer start (15:1x UTC).
- Heartbeats: 15:33 UTC step 8,722 (8.26 steps/s), 16:03 UTC step 23,260 (8.14), 17:03 UTC step 52,318 (8.23), 0 failed range reads.
  No stop of cf-528-from80k.
- 18:01:07 UTC: the trainer ends with code 0 after step 80,000 (it wrote the 80k and final pairs). stop_at.sh found the 80k pair
  at 18:01:12 UTC, and its SIGTERM found no process. **TRAINER END** 18:02:30 UTC (jobs10.py): 2.78 h, 8.0 steps/s on average.
  The losses CSV: 80,000 rows, steps 1 to 80,000 with no gap, 0 NaN or inf. Step 80,000: l_align 0.2381, sigreg_e 2.226,
  sigreg_t 2.872, sigreg_batch 6.575, sigreg_residual 9.290, loss 30.49. The mean of the last 1,000 rows (run 3b, its last 1,000
  rows): l_align 0.2309 (0.2558), sigreg_e 2.651 (2.601), sigreg_t 2.647 (4.401), sigreg_batch 8.228 (9.709), sigreg_residual
  11.788 (11.922), loss 34.55 (38.86).
- The saves on elisa and in S3: 0k, 1k, 5k, 10k, ..., 80k, final (38 of 38 files, md5 = box, 0 copy problems).
- 18:01:13 UTC: CREDIT before the 80k head (credit_heads10.sh): 32.44 USD, so far 3.36 USD, 10.21 USD at the end (limit 11.0),
  the other boxes 1.5703 USD/h, 15.91 USD of credit at the end.
- 18:02:30 UTC: HEAD GUARD 80k (so far 3.38 USD, 5 heads left x 1.15 h, total at the end 10.23 USD <= 11.0: start), **HEAD START
  80k** (follow_heads.sh 25463, train_head.py 25484, head_lookahead.py: 4 chunks, 32 threads, pieces of 1 MB, 23.4 GB on GPU 0).
- 18:04 UTC: head_saves10.sh (the numbered head saves to runner10/head_saves/) and end10.sh (it waits for QUEUE END).
- 19:07:26 UTC: CREDIT before the 60k head: 29.46 USD, so far 4.58 USD, 10.15 USD at the end, 16.02 USD of credit at the end.
- 19:12:33 UTC: **HEAD END 80k** (loss 0.1589 at step 15,000, 3.71 steps/s, 1.16 h). The head pair on elisa and in S3 (md5 = box:
  06eb1a57..., 7d58dc84...). HEAD GUARD 60k (so far 4.68 USD, 4 heads left x 1.16 h, total at the end 10.27 USD <= 11.0: start),
  HEAD START 60k, SCORE START 80k ts (slot 1). GPU 0: the head 24.8 GB + the score 1.9 GB.
- 19:23:33 UTC: SCORE END 80k ts: GM-MASE 1.3090, GM-CRPS 0.9357 (run 3b at 80k: 1.1518, 0.8199). Sent at once.
- The orchestrator (19:2x UTC) asked for the chain of this score. The answer: (1) the 80k head loaded checkpoints/<run>_80k.pth,
  md5 c2cb31dc53bb28878d1f88ce705db4a2 on the box (written 18:01:03 UTC, before the head start) = md5_record.tsv = the elisa file.
  (2) Each score loaded --head heads/checkpoints/<run>_80k_resblock_final.pth, md5 06eb1a57f75708d3460195cabeffa9a6 (= elisa).
  (3) The 80k head of run 3b ended at loss 0.1509 at step 15,000 (the same head seed 20260722, thus the same windows), this run
  0.1589. The heads of run 3b read a local copy (--data-root), this head reads the Hub stream.
- The 80k scores (stop 80k of this run = step 160k), at once as they came: 8,192: GM-MASE 1.2937, GM-CRPS 0.9190 (run 3b at 80k:
  1.1413, 0.8063), 19:28:34 UTC, 1,024: 1.4892, 1.0219 (run 3b 1.2506, 0.8522), 19:33:34 UTC.
- 20:16:20 UTC: CREDIT before the 40k head: 26.38 USD, so far 5.86 USD, 10.15 USD at the end, 16.04 USD of credit at the end.
- 20:20:36 UTC: HEAD END 60k (loss 0.1595 at step 15,000, 3.67 steps/s, 1.13 h). HEAD GUARD 40k (so far 5.94 USD, 3 heads left x
  1.13 h, total at the end 10.17 USD <= 11.0: start), HEAD START 40k. The 60k scores (step 140k): 32,768: GM-MASE 1.3161, GM-CRPS
  0.9253, 20:31:37 UTC, 8,192: 1.2987, 0.9070, 20:36:37 UTC, 1,024: 1.4921, 1.0217, 20:41:37 UTC.
- 21:25:58 UTC: CREDIT before the 20k head: 23.27 USD, so far 7.15 USD, 10.16 USD at the end, 16.02 USD of credit at the end.
- 21:30:39 UTC: HEAD END 40k (loss 0.1554 at step 15,000, 3.72 steps/s, 1.16 h). HEAD GUARD 20k (so far 7.24 USD, 2 heads left x
  1.16 h, total at the end 10.26 USD <= 11.0: start), HEAD START 20k. The 40k scores (step 120k): 32,768: GM-MASE 1.2766, GM-CRPS
  0.8987, 21:41:40 UTC, 8,192: 1.2402, 0.8727, 21:46:40 UTC, 1,024: 1.3647, 0.9276, 21:51:40 UTC.
- 22:33:47 UTC: CREDIT before the 10k head: 21.39 USD, so far 8.41 USD, 10.13 USD at the end, the other boxes 0.4718 USD/h (the box
  of runner9 is gone), 18.93 USD of credit at the end.
- 22:38:42 UTC: HEAD END 20k (loss 0.1527 at step 15,000, 3.80 steps/s, 1.12 h). HEAD GUARD 10k (so far 8.50 USD, 1 head left x
  1.12 h, total at the end 10.19 USD <= 11.0: start), HEAD START 10k. The 20k scores (step 100k): 32,768: GM-MASE 1.1724, GM-CRPS
  0.8314, 22:48:43 UTC, 8,192: 1.1520, 0.8196, 22:53:43 UTC, 1,024: 1.2394, 0.8460, 22:58:43 UTC.
- 23:52:46 UTC: HEAD END 10k (loss 0.1622 at step 15,000, 1.23 h, the stream slowed in the last 1,000 steps, from 4.05 to 1.35
  steps/s, 0 failed range reads). SCORE START 10k ts (slot 1) and ts_c8192 (slot 0) at once, then ts_c1024. The 10k scores (step
  90k): 8,192: GM-MASE 1.2047, GM-CRPS 0.8575, 23:57:46 UTC, 32,768: 1.2308, 0.8738, 00:00:46 UTC, 1,024: 1.2958, 0.8754, 00:01:46
  UTC.
- 00:01:47 UTC: RUN END (heads 10k 20k 40k 60k 80k, scores ok 15 of 15) and QUEUE END. No stop of the box, no resume, no HOLD.
- end10.sh (logs/end10.log): END CHECK 1 at 00:01:57 UTC, PULL END: 214 files on elisa, 0 mismatch, 48 .pth files on elisa and in
  S3, audit_s3.py 48 of 48 files, 0 problems (logs/audit_s3_from80k.txt), fetch_box_logs10.sh 15 files, 0 mismatch, the final pair
  in cf-528/permanent/ (<run>_160k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv). 00:03:41 UTC: vastrun-destroy
  68773330 cf-528-from80k, rc 0 (logs/destroy_cf-528-from80k.log): uptime 9 h 3 min, spent 10.07 USD. Tonk: the GPU booking and
  the machine retracted (0 left). head_saves10.sh: 30 files in runner10/head_saves/ (the 5k, 10k and 15k pairs of the 5 heads, md5
  = box), it slept after the destroy, thus the runner ended it by its PID.
- **The cost of the run: 10.07 USD** (cf-528-from80k, 9 h 3 min on demand at 1.1119 USD/h, the limit of the orchestrator: 11.0
  USD). The credit: 40.28 USD at 14:59:54 UTC (before the rent), 32.44 USD before the 80k head, 21.39 USD before the 10k head,
  19.01 USD at 00:03:41 UTC (logs/balance_*.txt). llm-rl-8 (0.4718 USD/h) and the box of runner9 also spent from it.
- Messages to the orchestrator: the box and its price, the trainer start, the trainer end, the 15 scores (one message each), the
  chain of the 160k score, the destroy and the cost.

## The scores

GM-MASE / GM-CRPS, 97 configs (results/<run>/scores.csv). Stop k of this run is step 80,000 + k of the training. Run 3b at 80k
(the start of this run): 1.1518 / 0.8199 (32,768), 1.1413 / 0.8063 (8,192), 1.2506 / 0.8522 (1,024).

| Step of the training | Stop | 32,768 | 8,192 | 1,024 |
|---|---|---|---|---|
| 90k | 10k | 1.2308 / 0.8738 | 1.2047 / 0.8575 | 1.2958 / 0.8754 |
| 100k | 20k | 1.1724 / 0.8314 | 1.1520 / 0.8196 | 1.2394 / 0.8460 |
| 120k | 40k | 1.2766 / 0.8987 | 1.2402 / 0.8727 | 1.3647 / 0.9276 |
| 140k | 60k | 1.3161 / 0.9253 | 1.2987 / 0.9070 | 1.4921 / 1.0217 |
| 160k | 80k | 1.3090 / 0.9357 | 1.2937 / 0.9190 | 1.4892 / 1.0219 |

The head losses at step 15,000 (the same windows for each head): 80k 0.1589, 60k 0.1595, 40k 0.1554, 20k 0.1527, 10k 0.1622
(the 80k head of run 3b: 0.1509).

## The files

The review diff of PR #532 was 876,956 characters before this commit (agents/review_texts.py, the limit 1,000,000). Each file adds
its path 2 times to that diff, a .gz file also. Thus collect10.sh makes few files, and only the main records stay as text:
- results/<run>/: scores.csv, run.env, score.env (text), <run>_losses.csv.gz, heads/<run>_<k>k_resblock_losses.csv.gz (5 heads),
  md5_record.tsv.gz, s3_record.tsv.gz, md5_check.txt.gz, eval.tar.gz (eval/<k>k/<label>_33e5df3d/: tries, end, score.log,
  summary.txt, all_results.csv of the 15 scores), logs.tar.gz (the logs of the run folder of the box), logs_box.tar.gz (the logs
  of the box outside the run folder), logs_elisa/start_checks_from80k.txt, logs_elisa/args_check_from80k_box.txt (text) and
  logs_elisa/records.tar.gz (the other records of this runner). gzip -n -9, and tar with sorted names, a fixed time and owner.
  Read a file with `zcat <f>.gz` or `tar -xzOf <f>.tar.gz <member>`. The plot scripts of the report read scores.csv and
  <run>_losses.csv.gz only.
- scripts/runner10/: RUNNER_NOTES.md, jobs10.json and box.env (text), and each other script of runner10 as <name>.gz. The files
  of runner8 that runner10 used unchanged stay in scripts/runner8/: s3_put.py (b8602dcd), audit_s3.py (d59560ef),
  box/first_look.sh (0458ae70), box_files/stream_hash.py (bcf7d7f4), la_stream_hash.py (adef8769), head_check7.py (b28061d7),
  hash_box_cf-528j.txt (a5de7321), head_hash_default_cf-528j.txt (8807d7c5), run_files/head_lookahead.py (256a4c1c) and
  train_lookahead.py (d70738ca). start10r.sh and resume10.sh (for a stop of the box) did not run: they stay out of the commit.
