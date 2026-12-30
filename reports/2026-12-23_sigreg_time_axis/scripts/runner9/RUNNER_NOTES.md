# Runner notes: RSphere λ=1/100, the stops 60k, 40k, 20k and 10k on cf-528r9 (run_brief_lambda100_stops.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run9/run_brief_lambda100_stops.md (2026-12-29 14:5x UTC). Orchestrator: SendMessage
to `orchestrate: jeremycochoy/contrastive-forecasting#528` (the cost, the box, the first head, each score, the end).

| Run (on disk) | Saves | Heads and scores | Box folder | Elisa mirror | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|
| ..._noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k | 10k 20k 40k 60k of runner8 | HEAD_CODE c2d3a0da, SCORE_CODE 33e5df3d | /workspace/cf528/<run> | cf-528/runner9/mirror | manual/cf_runs/cf-528/<run>/ckpt |

No trainer. The heads and the scores are those of the 80k head of runner8: run.env and score.env of results/<run>/, with STOPS
60 40 20 10 only (run.env gets one comment line at the top). The head order: 60k, 40k, 20k, 10k, one head at a time on GPU 0.

## Before the box (elisa)

- The 8 save files (the .pth and the _optimizer.pth of 10k, 20k, 40k, 60k) in cf-528/<run>/checkpoints/: the size and the md5 of
  each = its row in results/<run>/md5_record.tsv.gz, and each is in s3_record.tsv.gz (size and ETag = elisa).
- The code folders (logs/code_trees.txt): a new `git archive` of each commit (no reports/, paper/, experiments/, then
  paper/data/gift_eval/seasonal_naive.csv: the method of setup_box6.sh) has the tree md5 of the folder of runner8.
  - code_c2d3a0da (c2d3a0dac9e6f50b281e3bffc0d4467ae0fd6530, the heads): **61cde1ab98b3b9901da7965522ccbd0e**, 77 files.
  - code_33e5df3d (33e5df3da7e0eeda61018f02b310133453418eca, the scores): **4045c5bf525f603d15093bdd087b6c3a**, 74 files.
- train_head.py of c2d3a0da clips the head gradient at norm 1.0 (GRAD_CLIP, line 519), as the 80k head and each earlier head
  of the report. The orchestrator: keep the head code unchanged (the scores stay comparable). The runner adds no clip.
- The run folder (make_run9.sh, logs/make_run9.log, cf-528/box_run9/<run>/): the 9 scripts of box_run8/<run>/ (= the copies that
  ran on cf-528n), score.env and run.env of results/<run>/ (the diff of run.env: the comment line and STOPS), the 8 save files
  (size and md5 = md5_record.tsv.gz). 19 files, tree md5 8be934e629502f939038b30a57288628.
- The runner8 scripts that ran unchanged from the runner9 folder (logs/runner8_scripts_md5.txt, each = scripts/runner8/):
  offers8.py, rent8.sh, setup_box8.sh, gpu_tests8.sh, score_line8.py, s3_put.py, audit_s3.py, jobs8.py (6e1baa35, the module of
  jobs9.py), box/first_look.sh, box_files/ (stream_hash.py bcf7d7f4, la_stream_hash.py, head_check7.py, the hash files of cf-528j).
- The queue (jobs9.py, jobs9.json): jobs8.py as a module, with no trainer, a head gate (heads/<k>k.head_go, written by heads9.sh
  after the credit read), a cost guard on the total at the end (all the heads not done), one score slot next to a head, a tail
  slot (the 3 scores of the last stop at once), and the NaN and stall alarms of the head logs. Tests on elisa
  (test_jobs9/run_tests9.sh, test_jobs9.log): case a (the order, at most 1 score next to a head, the 3 scores of 10k at once),
  case b (the gates 4 s late: HEADS WAIT, no score on slot 0), case c (limit 0: NO MORE HEADS and HOLD, then limit 6.0: 4 heads),
  case d (a NaN line: ALARM NAN). 4 of 4 PASS.

## Cost and box

- 14:57 UTC: the filter of the brief gave 1 offer at 1.1119 or 1.1385 USD/h (host 220936, Maryland), thus a forecast of 5.3 to
  5.8 USD. Sent to the orchestrator before the rent. Its answer: rent the cheapest offer after the queue test, limit 6.0 USD.
  Runner10 rented 60188315 at 15:00 UTC.
- offers8.py at 15:11:18 UTC (logs/offers_before_rent.txt): 1 offer, 65889290 (host 220936, machine 148215, Maryland, 5,711 Mbps,
  reliability 0.9958), 1.08 + disk 0.0185 = 1.0985 USD/h. Credit 39.99 USD (logs/status_before_rent.txt).
- cf-528r9 = vast 68774945 (rent8.sh with LABEL=cf-528r9, logs/rent_cf-528r9.log): on demand (is_bid False, dph_total 1.0985),
  1 x RTX 5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs, a VM), 62 GB RAM, disk 100 GB. ssh -p 40063 root@131.226.219.15. Rented
  15:11:34 UTC, ssh at 15:13:53 UTC. First look: disk write 1.1 GB/s, read 406 MB/s, random 64 KB 2,272 IO/s.
- Tonk: machine cf-528r9 did:key:z6Mk6KCEprNroTz6P2Q36uWbwAFLXnt1DDRu2KV5LMEHZrY1, gpu-booking GPU 0
  did:key:z6MkDajJD7UiYBbEiUbj8dyJZ3nV5A6b9Khe9i3e4FxYbDbi.

## Before the heads (cf-528r9)

- setup_box8.sh (15:14:48 to 15:16:38 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches), GIFT-Eval data md5
  match, imports rc 0, both code trees MATCH (61cde1ab..., 4045c5bf...).
- The stream test (box/measure9.sh, 15:17:47 to 15:19:22 UTC, CPU, no token): stream_hash.py, the 30 hashes = hash_box.txt of
  cf-528j, **10.67 batches/s** after batch 10. The run path (head_lookahead.py 256a4c1c): 30 of 30 trainer batches, 20 of 20 head
  batches = the hash files of cf-528j.
- The GPU tests of c2d3a0da (gpu_tests8.sh, GPU 0, 15:17:49 to 15:21:43 UTC): test_kernels 146 passed, test_sigreg_residual 15
  passed, test_lambda 14 passed (rc 0 each).
- start9.sh (logs/start9.log): the cost forecast 5.54 USD (limit 6.0), the credit 39.56 USD. The run folder on the box (tree md5
  8be934e6 on both sides). The 8 save files on the box: size and md5 = md5_record.tsv.gz. 15:22:46 UTC: heads9.sh, CREDIT before
  the 60k head (39.53 USD, total at the end 5.52 USD), heads/60k.head_go. 15:23:02 UTC: QUEUE START (jobs9.py, JOBS_SLEEP=20).
- **HEAD START 60k** 15:23:02 UTC (HEAD GUARD: total at the end 5.53 USD <= 6.0). The check of the head process (PID 7749): on
  GPU 0, 22,762 MiB at the start, the environment of run.env (CUDA_VISIBLE_DEVICES=0, HEAD_LOOKAHEAD=4,
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1, 3 threads, no token, no HF_HUB_OFFLINE), the command of the 80k head with the 60k save.

## Run
- The heads (logs/run_folder/events.log of the box, logs/events_elisa.log). Each head: alone on GPU 0 for its first stop of
  scores, then next to one score of the stop before it (slot 1), 0 failed range reads, 0 NaN lines. Each head: 8 saves (5k, 10k,
  15k, final, each with its _optimizer.pth) on elisa (md5 = box) and in S3 (size and ETag = elisa), about 95 to 124 s after its end.

  | Stop | Credit before the head (UTC, USD) | Guard total (USD) | Head start | Head end | Wall time | Loss at 15,000 | Steps/s at the end |
  |---|---|---|---|---|---|---|---|
  | 60k | 15:22:46, 39.53 | 5.53 | 15:23:02 | 16:33:25 | 70 min | 0.1656 | 3.73 |
  | 40k | 16:28:41, 36.59 | 5.60 | 16:33:25 | 17:44:28 | 71 min | 0.1795 | 3.79 |
  | 20k | 17:40:10, 33.38 | 5.64 | 17:44:28 | 18:53:30 | 69 min | 0.2127 | 3.66 |
  | 10k | 18:49:06, 30.31 | 5.55 | 18:53:30 | 20:02:33 | 69 min | 0.1767 | 3.48 |

  The 60k head was slow at its start (2.84 steps/s at step 500, 3.13 at 1,000, then 3.5 to 3.8): the box received 387 MB/s, the
  CPU was 80 % idle with no steal. The credit forecast at the last score stayed at 26.4 to 26.6 USD (other boxes 1.58 USD/h).
- The scores (score.py of 33e5df3d, 97 configs, slot 1 next to the next head, one at a time). GM-MASE / GM-CRPS:

  | Stop | 32,768 (ts) | 8,192 (ts_c8192) | 1,024 (ts_c1024) | End of the 3 (UTC) |
  |---|---|---|---|---|
  | 60k | 1.3811 / 0.9588 | 1.3718 / 0.9509 | 1.3777 / 0.9389 | 16:53:06 |
  | 40k | 1.4866 / 1.0234 | 1.4519 / 1.0023 | 1.4535 / 0.9909 | 18:04:08 |
  | 20k | 1.6137 / 1.1128 | 1.5642 / 1.0787 | 1.5220 / 1.0339 | 19:13:11 |
  | 10k | 1.4893 / 1.0275 | 1.4678 / 1.0132 | 1.4702 / 0.9980 | 20:10:14 (the 3 at once, slots 2, 1, 0) |

  20:10:14 UTC: RUN END of λ=1/100 (the heads 60k 40k 20k 10k, 12 of 12 scores ok). The 32 head saves on elisa and in S3.
  Each sent to the orchestrator as it came (logs/scores_sent.tsv, score_line8.py: with λ=1/10 and run 3b at the same stop).
- The orchestrator, 19:1x UTC: one more job after the 3 scores of 10k, a limit of 7.5 USD. The control: one head on the 80k save of
  run 3b (<run 3b>_r4_80k.pth, md5 b649455a) with the head setup of the λ=1/100 heads, then its 3 scores (SCORE_CODE 33e5df3d), in
  results/<run 3b>/head_check_c2d3a0da/ and s3://model.artifacts/manual/cf_runs/cf-528/<run 3b>/head_check_c2d3a0da/. 19:28:25 UTC:
  end9.sh stopped by its PID (3726732), and a file HOLD in /workspace/runner9 (no queue end before the control run is in the queue).
- The control run folder (make_run9c.sh, logs/make_run9c.log, cf-528/box_run9/head_check_c2d3a0da/): the 9 scripts and score.env
  of the runner9 run folder, run.env of runner9 with RUN of run 3b, no FLAGS, STOPS 80 and its own compile cache. The save and
  its _optimizer.pth from 3sphere_cf-528e/checkpoints/ (1526789 b649455a..., 3070142 9275fe46..., = md5_record_3sphere.tsv of run
  3b). 13 files, tree md5 661b4e85cd1ec513e7dc019896d24817 on elisa and on the box (/workspace/cf528/head_check_c2d3a0da).
- 19:32:32 UTC: pull9c.sh (the final pair to elisa runner9/mirror_check/ and to the new S3 prefix only: the head keeps the
  default name <run 3b>_r4_80k_resblock, the name of the original 80k head of run 3b in ckpt/), heads9c.sh (the control run in
  jobs9.json once the 3 scores of 10k run, the credit after them, the gate, HOLD out at the head start, the pair check) and end9c.sh
  (end9.sh for the 2 runs and the 2 mirrors).
- 20:02:47 UTC: the control run in jobs9.json of the box (the 3 scores of 10k ran). 20:10:19 UTC: CREDIT before the control head
  (26.67 USD, total at the end 6.96 USD, limit 7.5). **HEAD START 80k (control)** 20:10:34 UTC (HEAD GUARD: total 6.97 USD): c2d3a0da
  train_head.py through head_lookahead.py, --backbone <run 3b>_r4_80k.pth --head resblock --covariates --schedule linear --steps
  15000, HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no token, no HF_HUB_OFFLINE, alone on GPU 0 (22,762 MiB). 20:10:50 UTC:
  HOLD out of the queue folder (logs/HOLD_runner9_check.txt of the box).
- 21:21:57 UTC: **HEAD END 80k (control)**, loss 0.1510 at step 15,000 (the 80k head of run 3b: 0.1509), 3.73 steps/s, wall time
  71 min, 0 failed range reads, 0 NaN lines. 21:23:39 UTC: HEAD SAVED, the final pair (6806142 7df62579..., 13628955 649d0618...) on
  elisa (mirror_check/) and in s3://model.artifacts/manual/cf_runs/cf-528/<run 3b>/head_check_c2d3a0da/ (0 files under ckpt/).
- The 3 control scores at once (slots 2, 1, 0), 21:21:57 to 21:29:37 UTC. GM-MASE / GM-CRPS, 97 configs, against the 80k scores of
  run 3b (results/<run 3b>/scores.csv):

  | Context | Control (run 3b 80k save, the λ=1/100 head setup) | Run 3b at 80k | Control minus run 3b |
  |---|---|---|---|
  | 32,768 (ts) | 1.1518 / 0.8196 | 1.1518 / 0.8199 | +0.0000 / -0.0003 |
  | 8,192 (ts_c8192) | 1.1419 / 0.8066 | 1.1413 / 0.8063 | +0.0006 / +0.0003 |
  | 1,024 (ts_c1024) | 1.2511 / 0.8546 | 1.2506 / 0.8522 | +0.0005 / +0.0024 |

## End

- 21:29:37 UTC: RUN END of the control (the head 80k, 3 of 3 scores ok) and QUEUE END. end9c.sh (logs/end9c.log): END CHECK 1 at
  21:30:03 UTC. PULL END of pull9.sh (163 files on elisa, 0 mismatch, 32 head saves on elisa and in S3) and of pull9c.sh (46
  files, 0 mismatch, the 2 files of the pair). Each score of the 2 runs on elisa. audit_s3.py: 32 of 32 and 2 of 2 files, 0
  problems (logs/audit_s3_mirror.txt, logs/audit_s3_mirror_check.txt). fetch_box_logs9.sh: 17 files, 0 mismatch. 21:31:38 UTC:
  vastrun-destroy 68774945 cf-528r9, rc 0 (logs/destroy_cf-528r9.log): uptime 6 h 19 min, spent 6.95 USD. Tonk: the GPU booking
  and the machine retracted (0 left). No runner9 process left on elisa.
- **The cost: 6.95 USD** (cf-528r9, 6 h 19 min on demand at 1.0985 USD/h. The limits: 6.0 USD, then 7.5 USD with the control).
  No stop of the box. The credit: 39.99 USD at 15:11 UTC (before the rent), 23.03 USD at 21:31 UTC (logs/balance_after.txt).
  llm-rl-8 (0.4718 USD/h) and cf-528-from80k of runner10 (1.1119 USD/h) also spent from it.
- Faults of runner9, with no effect on the results: the heartbeat line of jobs9.py reads the head log of each run for the head
  job of any run (thus "lambda100 head 80k: no step line yet" next to the control head). The stray waiter at 20:1x UTC (started
  and ended by the runner within 1 s).

## The commit (results/<run>/, results/<run 3b>/head_check_c2d3a0da/, scripts/runner9/)

At 15:3x UTC the review input of PR #532 was 909,415 characters (limit 1,000,000), thus only 8 text files: scores.csv (15 rows),
runner9/run.env, the control scores.csv (3 rows) and run.env, jobs9.py, jobs9.json, box.env, this file. The score tables, the head
losses and the other scripts are .gz (zcat). The logs, the records of the copies (md5_record.tsv, s3_record.tsv, md5_check.txt),
and score.log, tries and end of each score are in one logs.tar.gz for each run (tar -tzf for the list). The runner8 scripts that
ran unchanged stay in scripts/runner8/ (logs/runner8_scripts_md5.txt in the archive).
