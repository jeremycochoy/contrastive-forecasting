# Runner notes: RSphere λ=1/100 on cf-528n (run_brief_lambda100.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run8/run_brief_lambda100.md (2026-12-28 13:5x UTC). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (the credit, the box, the trainer start, each score, the cost).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| lambda100 | ..._noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k | c2d3a0da (git archive) | rsphere_lambda100.env of c2d3a0da | 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

The change of the brief: `--lambda 0.01`. The loss is 0.01 x (sigreg_e + sigreg_t + sigreg_batch + sigreg_residual) + 0.99 x
l_align. No local copy of GiftEvalPretrain: the trainer and the head read the Hub stream, with no token
(HF_HUB_DISABLE_IMPLICIT_TOKEN=1). The scripts are those of runner7 with the names of runner8, and the changes below.

## Before the box (elisa)

- The code folder: /home/jupyter/cf_runs/cf-528/code_c2d3a0da, `git archive c2d3a0da` with no reports/, paper/, experiments/,
  then paper/data/gift_eval/seasonal_naive.csv (the method of setup_box6.sh). 77 files, each equal to the commit. Tree md5 (the
  SUMS of setup_box6.sh): **61cde1ab98b3b9901da7965522ccbd0e**. data.py is the same file as in code_33e5df3d_cdn of runner7.
- Args check (args_check8.py = args_check7.py with ALLOWED for lambda100, logs/args_check_lambda100_elisa.txt): PASS. Against
  run3b.env, both read by c2d3a0da: only align_weight (10.0 to 1.0), sigreg_lambda (None to 0.01) and run_name differ, 79 args
  equal. Part 2 (run3b.env with c2d3a0da against 33e5df3d): 76 keys in both codes, equal. The new flags of c2d3a0da: completep
  False, mup_rule None, residual_before_sphere false, sigreg_f_batch 0.0, sigreg_f_t 0.0, sigreg_lambda None. 369,611 parameters.
- AdamW groups (adamw_groups8.py, logs/adamw_groups_lambda100_elisa.txt): 1 group, lr 0.001, weight decay 0.1, eps 1e-08, betas
  (0.9, 0.98), multipliers lr 1.0, weight decay 1.0, eps 1.0, no lr_mult, 63 tensors, 369,611 parameters (mup_rule None: no muP).
- The same model in both codes (same_init8.py, logs/same_init_c2d3a0da_33e5df3d.txt): the FLAGS of run3b.env, seed 1, on the CPU:
  72 tensors, the keys, shapes and values are equal bit for bit, and config_of is equal. Thus score.py of code_33e5df3d (score.env
  of run 3b, unchanged) reads the save of c2d3a0da. train_head.py, score.py, loss.py, latents.py are the same files in both codes.
- The credit (vastrun-balance): 6.50 USD at 13:42 UTC, with llm-rl-8-rl-generation at 0.4718 USD/h. The forecast (4.6 h of the
  box at 0.9519 USD/h, 4.38 USD) put the credit at 0 at about 18:15 UTC, before the last score. Sent to the orchestrator at once
  (13:4x UTC). Its answer: "OK, continue on cf-528n", and a top-up request to the user. The credit was 31.17 USD at 14:01 UTC.

## Box

- offers8.py (logs/offers_first.txt at 13:43 UTC, logs/offers_before_rent.txt at 13:47 UTC): 1 x RTX 5090, on demand, inet_down_cost
  0, 4,000 Mbps or more, not CN, reliability 0.99 or more, disk 100 GB or more. The kit drops an on-demand offer above max_bid
  (dph_total, 0.80 USD/h by default), thus offers8.py gives max_bid 2.0. One offer passed: 66662883 (host 220936, machine 154855,
  California, 7,087 Mbps, reliability 0.9969), 0.9333 + disk 0.0185 = 0.9519 USD/h.
- cf-528n = vast 68546434 (rent8.sh, logs/rent_cf-528n.log): on demand (vastrun-status: is_bid False, dph_total 0.9519), 1 x RTX
  5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs, a VM), 62 GB RAM, disk 100 GB, driver 580.178.04, CUDA 13.0. Image
  pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40048 root@131.226.222.25. Rented 13:48:06 UTC, ssh at 13:50:22 UTC.
  Credit 6.45 USD at 13:47:58 UTC (logs/balance_before.txt).
- First look (box/first_look.sh, logs/box_first_look_cf-528n.txt): disk write 765 MB/s, read 241 MB/s, random 64 KB 1,524 IO/s.
- Tonk (logs/tonk_*_cf-528n*.txt): machine cf-528n did:key:z6Mk6UtbzswpMqptyPP1H1sAsurEhd6XS1CeE938oGF89XoG, gpu-booking GPU 0
  did:key:z6MkCaSu28d1jsbQ1kt6jyHNAXSvRymWo4JawfYw5ffFugSb.

## Before the trainer (cf-528n)

- setup_box8.sh (logs/setup_box8.log, 13:51 to 13:53 UTC): gcc, seed_gift_eval.sh (174 files, 1,512 MB, 1 size mismatch:
  bitbrains_rnd/H). setup_base_box.sh copies the GIFT-Eval data of elisa, then: GIFT-Eval data md5 match (the md5 of the tree,
  with the names of the files), imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_c2d3a0da 61cde1ab... (the
  trainer and the head), /workspace/code_33e5df3d 4045c5bf525f603d15093bdd087b6c3a (the scores, part 2 of the args check): MATCH.
- The stream test (box/measure8.sh, logs/measure8.log, 13:54 to 13:56 UTC, CPU only, no token, the python of the trainer):
  1. stream_hash.py of the orchestrator (run6/, md5 bcf7d7f4), 300 batches: the 30 hashes = hash_box.txt of cf-528j, and **9.98
     batches/s** after batch 10 (5 or more: start), 21.9 MB per batch. These rows of seed 1 were read on cf-528j, k and m: the CDN
     cache can give this rate (runner7: test 1 on cf-528j gave 4.72 at the first read, test 5 gave 7.11 at a second read).
  2. The stream path of the run folder (head_lookahead.py 256a4c1c, 4 chunks, 32 threads, pieces of 1 MB): la_stream_hash.py, 30
     of 30 trainer batches = hash_box.txt of cf-528j. head_check7.py: 20 of 20 head batches = head_hash_default.txt of cf-528j.
- GPU tests of the run tree (gpu_tests8.sh, GPU 0, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/gpu_tests_c2d3a0da,
  13:55:56 to 14:00:48 UTC, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed, test_lambda 14 passed (rc 0
  each).
- Run folder (make_run8.sh, logs/make_run8_lambda100.log, /home/jupyter/cf_runs/cf-528/box_run8/): the 7 scripts and score.env of
  box_run/<run 3b>/ unchanged. run.env = the run.env of run 3b with RUN and FLAGS of rsphere_lambda100.env (no --data-root), CODE
  and HEAD_CODE /workspace/code_c2d3a0da, STOPS 80, HEAD_FLAGS without --data-root, no HF_HUB_OFFLINE,
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HEAD_LOOKAHEAD=4, TRAIN_LOOKAHEAD=4 (as runner7), TORCHINDUCTOR_CACHE_DIR=
  /workspace/inductor_cache/lambda100. head_lookahead.py 256a4c1c (the file 520d4254 of runner7 with its docstring in
  ASD-STE100, the same code), train_lookahead.py d70738ca. The saves: the defaults of train.py (--save-every 5000, --save-at
  250,1000,166000): 0k (step 250), 1k, 5k, 10k, 15k, ..., 80k, final. Thus the 7 saves of the brief come with no new flag. md5 of
  the folder on both sides: 2be765e8706a1037983034a12e448a90.
- The cost before the trainer (start8.sh, 14:01:41 UTC): so far 0.22 USD, the rest 4.44 h (trainer 2.89 h, head 1.15 h, scores
  0.25 h, end 0.15 h): **4.44 USD at the end** (limit 5.5). Credit 31.17 USD.
- Args check on the box (logs/args_check_lambda100_box.txt): PASS, the same lines as on elisa.
- The queue (jobs8.py, jobs8.json): jobs7.py with 2 changes. (1) The score gate of the orchestrator: a score of stop k starts
  only with the file heads/<k>k.scores_go (scores_gate8.sh of elisa writes it). (2) A stop of the cost guard (limit 5.5 USD)
  writes the file HOLD: the queue does not end and end8.sh does not destroy the box before the answer of the orchestrator.
  Slot 0 = GPU 0 (the trainer, then the 80k head, then a score), slots 1 and 2 = score-only slots on GPU 0: the 3 scores at once.
  Tests on elisa (test_jobs8/make_fake8.sh): case f (the gate, then the 3 scores at once), case g (the guard stop and HOLD, then
  the runner raises the limit and removes heads_stopped: the head and the scores run), case h (the guard stop, then HOLD removed:
  RUN END with no head). Case g found a fault of the first version (md5 f9a54dc6): run_end wrote logs/run.end at the guard stop,
  thus a later head kept a stale run.end. The fix (md5 1c49d050): no run.end while heads_stopped and HOLD exist. 14:12:31 UTC:
  the queue on the box started again with the fix (the old jobs8.py, PID 7639, ended by its PID. The trainer runs in its own
  session. The box kept a copy jobs8_v1.py).

## Run

- 14:02:21 UTC: QUEUE START (jobs8.py PID 7639), then the file go. 14:03:16 UTC: **TRAINER START** from step 0 (supervise.sh
  7715, trainer PID 7760, through train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The
  environment: CUDA_VISIBLE_DEVICES=0, HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads,
  expandable_segments, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda100. "Hub token: no" (run.sh).
- First 5 CSV rows (logs/start_checks_lambda100.txt): loss = 0.01 x the 4 SIGReg terms + 0.99 x l_align, max relative gap 1.19e-07.
- Step 1 against RSphere λ=1/10 (results/<λ=1/10 run>/<run>_losses.csv.gz): sigreg_e 30.522316, sigreg_t 14.072216 and
  sigreg_batch 14.226579 equal bit for bit, l_align 1.9390109 (λ=1/10 1.9390115), sigreg_residual 17.952833 (17.952858): max
  relative gap 1.38e-06 (limit 1e-05). Loss at step 1: 2.687360.
- 14:05 UTC: 7.76 to 8.07 steps/s (ETA 2.8 h), GPU 0 46 to 70 %, 6,792 MiB, 0 failed range reads.
- The puller (pull8.sh): the 0k pair (14:06:49 UTC) and the 1k pair (14:09 UTC) on elisa and in S3 (md5 = box, by ls and the records).
- The orchestrator (13:5x UTC), 2 additions: "(1) right after the 80k head ends, copy the head to elisa and to S3, before the
  scores. (2) before the scores, read the credit. If it is below the cost of the 3 scores + the end + 0.3 USD, send me the numbers
  and start the scores anyway." Thus scores_gate8.sh (from 14:06 UTC on elisa): it waits for heads/80k.done, writes KICK (pull8.sh
  then polls at once), waits for the md5 and S3 rows of the head pair, reads the credit, then writes heads/80k.scores_go.
- Messages to the orchestrator: the credit forecast (13:4x UTC), the box and its price (13:5x UTC), the trainer start (14:0x UTC).
- 14:16 UTC: credit_head8.sh on elisa (the brief: "Read the credit ... before the head"): at the 80k save of the trainer, the
  credit and the cost forecast (one event CREDIT before the head). For a stop of the box: resume8.sh and start8r.sh (start8.sh
  with the changes of start7r.sh, the cost from the step of the resume, the guard of the new box in jobs8.json).
- Heartbeats: 15:02 UTC step 27,118, 15:52 UTC step 50,600 (7.96 steps/s), 0 failed range reads. No stop of cf-528n.
- 16:55:03 UTC: stop_at.sh: the 80k pair loads (step 80,000), SIGTERM to the trainer (code 143). The trainer wrote the final pair
  before the SIGTERM, and the pair loads. **TRAINER END** 16:55:04 UTC: 2.86 h, 7.8 steps/s on average. The losses CSV: 80,000 rows, steps 1 to 80,000
  with no gap, 0 NaN or inf. Step 80,000: l_align 0.1460, sigreg_e 1.98, sigreg_t 5.07, sigreg_batch 9.22, sigreg_residual 16.87
  (λ=1/10 at step 80,000: 0.5381, 1.77, 2.35, 6.22, 7.51).
- The saves on elisa and in S3: 0k, 1k, 5k, 10k, 15k, ..., 80k, final (38 of 38 files, md5 = box, 0 copy problems).
- 16:55:30 UTC: CREDIT before the head (credit_head8.sh): 27.03 USD, so far 2.97 USD, 4.45 USD at the end.
- 16:55:36 UTC: HEAD GUARD 80k (so far 2.97 USD, total 4.45 USD <= 5.5: start), **HEAD START 80k** (head_lookahead.py: 4 chunks,
  32 threads, pieces of 1 MB, 24,804 MiB, alone on GPU 0). 3.07 steps/s at step 500 (with the start). 16:56:38 UTC:
  head_saves8.sh (the numbered head saves to runner8/head_saves/) and end8.sh (it waits for QUEUE END).
- The head: 3.97 to 4.16 steps/s after step 1,000 (alone on GPU 0), 0 failed range reads. head_saves8.sh: the 5k and 10k head
  saves on elisa (md5 = box).
- 18:00:39 UTC: **HEAD END 80k** (loss 0.1572 at step 15,000, 4.05 steps/s, wall time 65 min). SCORES WAIT 80k (the gate).
- scores_gate8.sh: 18:00:16 UTC heads/80k.done, then KICK. 18:01:16 UTC: the head pair on elisa (md5 = box: 66fcc81f..., 67e676b6...)
  and in S3 (size and ETag = elisa), 60 s after the end of the head. 18:01:18 UTC: credit 25.47 USD, above the 3 scores + the end
  + 0.3 USD (0.68 USD). 18:01:21 UTC: heads/80k.scores_go on the box, SCORES GO.
- 18:01:39 UTC: SCORE START 80k ts, ts_c8192 and ts_c1024 at once on GPU 0 (slots 2, 1 and 0).
- The 80k scores (score.py of 33e5df3d, 97 configs), against RSphere λ=1/10 and run 3b (λ=1/41) at 80k (results/<run>/scores.csv):

  | Context | GM-MASE | GM-CRPS | λ=1/10 GM-MASE | λ=1/10 GM-CRPS | Run 3b GM-MASE | Run 3b GM-CRPS | End (UTC) |
  |---|---|---|---|---|---|---|---|
  | 32,768 (ts) | 1.3189 | 0.9139 | 1.4665 | 1.0147 | 1.1518 | 0.8199 | 18:10:40 |
  | 8,192 (ts_c8192) | 1.3104 | 0.9072 | 1.4467 | 0.9970 | 1.1413 | 0.8063 | 18:07:39 |
  | 1,024 (ts_c1024) | 1.3534 | 0.9223 | 1.4431 | 0.9791 | 1.2506 | 0.8522 | 18:06:39 |

  Each sent to the cf#528 orchestrator as it came (logs/scores_sent.tsv). The 3 scores at once: 9 min.
- 18:10:40 UTC: RUN END (heads 80k, scores ok 3 of 3) and QUEUE END.
- end8.sh (logs/end8.log): END CHECK 1 at 18:10:51 UTC, PULL END 0 mismatch (95 files on elisa, 40 .pth files on elisa and in S3),
  audit_s3.py 40 of 40 files, 0 problems (logs/audit_s3_lambda100.txt), fetch_box_logs8.sh 17 files with 0 mismatch, the final pair
  in cf-528/permanent/ (<run>_lambda100_80k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv). 18:12:44 UTC: vastrun-destroy
  68546434 cf-528n, rc 0 (logs/destroy_cf-528n.log): uptime 4 h 24 min, spent 4.20 USD. Tonk: the GPU booking and the machine
  retracted (0 left). head_saves8.sh: 6 files in runner8/head_saves/ (the 5k, 10k and 15k pairs of the head, md5 = box). It slept
  after the destroy, thus the runner ended it by its PID (80293).
- **The cost of the run: 4.20 USD** (cf-528n, 4 h 24 min on demand at 0.9519 USD/h, the limit of the brief: 5.5 USD). No stop of
  the box, no resume. The credit: 6.50 USD at 13:42 UTC, 6.45 USD at 13:47:58 UTC (before the rent), 31.17 USD at 14:01 UTC (a
  top-up), 27.03 USD before the head, 25.47 USD before the scores, 25.20 USD at 18:13 UTC (logs/balance_*.txt). llm-rl-8 also
  spent from it (0.4718 USD/h).
- Messages to the orchestrator: the credit forecast, the box, the trainer start, the trainer end, the 3 scores (2 messages), the
  destroy and the cost.
- The STE lint of the repo (./.vale/ste-lint.sh) on the files of the commit: 1 semicolon in the docstring of jobs8.py. Fixed in
  the docstring only (the code without the module docstring is the same: ast.dump). Thus the committed jobs8.py (md5 6e1baa35)
  differs from the file that ran on the box from 14:12:31 UTC (md5 1c49d050849d91a8e36da63e17f7f841). Before 14:12:31 UTC the box
  ran the first version (md5 f9a54dc6), with the run_end fault of test_jobs8/case_g.
