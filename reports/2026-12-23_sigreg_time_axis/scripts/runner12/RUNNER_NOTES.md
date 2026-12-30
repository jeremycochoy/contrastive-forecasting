# Runner notes: RSphere λ=1/10 from its 80k save to 160k on cf-528-l10-from80k (run_brief_lambda10_from80k.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run12/run_brief_lambda10_from80k.md (2026-12-30 11:27 UTC). Orchestrator:
SendMessage to `orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, each score, the cost).
Runner12 is the session `experiment: .../issues/528 [d65dea]`. Runner11 (`[2b70e2]`, box cf-528-l100-from80k) is not mine.

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| lambda10_from80k | <λ=1/10 run>_from80k_seed2_d2z80k | c2d3a0da (git archive) | rsphere_lambda10_from80k.env of cd651826 | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

<λ=1/10 run> = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.

The run: `rsphere_lambda10.env` with `--seed 2` and `--init-from` the 80k save of λ=1/10. `--init-from` gives a new AdamW, new
rates (a new D2Z of 80k steps) and a new stream. Step k of this run is step 80,000 + k of the training. The loss is that of the
first 80k of λ=1/10: 9 x l_align + 1 x each of the 4 SIGReg terms (--align-weight 2.25, no --lambda; POOLED_WEIGHT 4 x 2.25 in
train.py of c2d3a0da). The λ=1/10 losses CSV confirms it: over its last 1,000 rows and its first 5 rows, loss = 9 x l_align + the
4 terms (largest relative gap 1.1e-07); the means of its last 1,000 rows are l_align 0.5780 and sigreg_e 2.4986 (= the brief). No
grad clip (the resolved grad_clip is 0.0). The trainer and the heads read the Hub stream, with no token
(HF_HUB_DISABLE_IMPLICIT_TOKEN=1).

## The scripts (runner11 to runner12)

The runner11 scripts are in /home/jupyter/cf_runs/cf-528/runner11/ (runner11 is live: read only). Each runner12 script is a copy
with a new name. tools/port12.py makes the copy: a new header paragraph, then "The text of runner11:" and the old header, and in
the code the names of runner11 to those of runner12 and the values of λ=1/100 from 80k to those of λ=1/10 from 80k
(PORT_BODY=0: no change of the code). tools/bodydiff.sh shows the diff of the code parts. The changes of the code:

- offers12.py, rent12.sh (label cf-528-l10-from80k), setup_box12.sh, gpu_tests12.sh, box/measure12.sh, wait12.sh,
  head_saves12.sh, pull12.sh, fetch_box_logs12.sh, end12.sh, resume12.sh, test_jobs12/make_fake12.sh: the names and the run only.
- make_run12.sh: the base folder is the run folder of runner11 (box_run11/<λ=1/100 run>_from80k_seed2_d2z80k/, tree md5
  22a0e25197671ed320afc2658dc7fc96; its 10 files = those of box_run8/<λ=1/100 run>/, the base of runner11). The FLAGS must have
  --align-weight 2.25 and no --lambda.
- args_check12.py: one new ALLOWED entry, lambda10_from80k = {seed, init_from, run_name}.
- jobs12.py: the file names (jobs12.json, jobs12.log, the log prefix) and the gate name in HEAD WAIT (credit_gate12.sh).
- start12.sh and start12r.sh (tools/edit_start12.py, tools/edit_start12r.py): the credit gate of the brief before the trainer
  (step 2: credit - (the trainer hours + 0.25 h + 0.15 h) x max(2.57 USD/h, the live sum of the running boxes) >= 3.0 USD, else
  ABORT); the loss checks of λ=1/10 (9 x l_align + the 4 terms; at step 1, l_align < 0.90 and sigreg_e < 6); --align-weight 2.25
  and no --lambda in the command.
- credit_gate12.sh: RATE_MIN 2.57 USD/h (runner11: 1.517). The same reads: at the 80k save of the trainer, then at step 14,000
  of the head before.
- score_line12.py: the reference is results/<λ=1/10 run>/scores.csv at 80k.
- collect12.sh: the script list of runner12.
- New: box_prep12.sh (the steps that runner11 did by hand between setup_box11.sh and start11.sh: the first look, the init file
  on the box with its md5, the test files, the start of the stream test and of the GPU tests), test_jobs12/run_cases12.sh.
- Unchanged copies of runner11: s3_put.py, audit_s3.py, box/first_look.sh, box_files/ (8 files, the same md5 as runner11).

## Before the box (elisa)

- The init file: <λ=1/10 run>_80k.pth of s3://model.artifacts/manual/cf_runs/cf-528/<λ=1/10 run>/ckpt/. S3: size 1,527,213, ETag
  03d464fda2af3242d612909d6ff2c444. The download to runner12/init/: md5 03d464fd = md5_record.tsv of λ=1/10 = the brief, and the
  same bytes as the elisa file of cf-528/<λ=1/10 run>/checkpoints/ (logs/init_file_md5.txt).
- The code folder: /home/jupyter/cf_runs/cf-528/code_c2d3a0da (tree md5 61cde1ab98b3b9901da7965522ccbd0e).
- Run folder (make_run12.sh, logs/make_run12_lambda10_from80k.log, /home/jupyter/cf_runs/cf-528/box_run12/<run>/): against the
  run folder of runner11, only RUN, FLAGS (--lambda 0.01 to --align-weight 2.25, the init file, the run name) and
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda10_from80k differ. score.env, the 7 scripts, head_lookahead.py (256a4c1c)
  and train_lookahead.py (d70738ca): the same files.
- Args check on elisa (args_check12.py, rnd venv python, torch 2.9.1, CPU; logs/args_check_lambda10_from80k_elisa.txt): PASS.
  Against rsphere_lambda10.env of cd651826 (logs/rsphere_lambda10_cd651826.env), both read by c2d3a0da: only init_from (None to
  /workspace/init/<λ=1/10 run>_80k.pth), run_name and seed (1 to 2) differ, 79 args equal, grad_clip 0.0 (no clip). No part 2.
  Part 3: 369,611 parameters, the arch_config of the init file = that of the model. Part 4: train.check_init accepts the file.
- The queue test (test_jobs12/run_cases12.sh, logs/test_jobs12_case_*.txt), the 3 cases of runner11: case a (all gate files: the
  trainer alone, the 5 heads in the order 80k 60k 40k 20k 10k one at a time, at most one score next to a head, 15 of 15 scores,
  QUEUE END), case b (limit 0: NO MORE HEADS, the files HOLD and heads_stopped, no head, no QUEUE END), case c (the 80k file
  only, then one file 6 s after each head: one HEAD WAIT for each head, each head starts within 1 s of its file, 15 of 15
  scores, QUEUE END).

## Box

- offers12.py (logs/offers_first.txt, 11:40:19 UTC): 1 offer, 65889317 at 1.1119 USD/h. A new search before the rent
  (logs/offers_before_rent.txt, 11:41:28 UTC): 1 offer, 60188315 (host 220936, machine 129810, Maryland, 4,399 Mbps, reliability
  0.9984), 1.0533 + disk 0.0185 = 1.0719 USD/h. The cost forecast at that price: about 10.0 USD at the end (limit 11.5).
- cf-528-l10-from80k = vast 68955987 (rent12.sh, logs/rent_cf-528-l10-from80k.log): on demand (is_bid False, dph_total 1.07185),
  1 x RTX 5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs), 62 GB RAM, disk 100 GB, driver 595.91.07, CUDA 13.2
  (logs/status_cf-528-l10-from80k.txt). Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40067 root@131.226.219.24.
  Rented 11:41:36 UTC (the create call), ssh at 11:44:02 UTC. box.env: PRICE 1.0719, RENT 2026-12-30T11:41:36Z, EXTRA_USD 0.
- Tonk (logs/tonk_*_cf-528-l10-from80k*.txt, tonk.env): machine cf-528-l10-from80k
  did:key:z6Mk3uNjgCoDhgTuCN2bnMNpPCUEeQb7dxZ1hJhKg6gZjFC1, gpu-booking GPU 0 did:key:z6MkEcfR4HBKgBtJ8V2LjeoHCjENzfgraxXLxVdr5ZVrxY1t.

## Before the trainer (cf-528-l10-from80k)

- setup_box12.sh (logs/setup_box12.log, 11:44 to 11:46 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches),
  setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_c2d3a0da
  61cde1ab... (the trainer and the heads), /workspace/code_33e5df3d 4045c5bf... (the scores): MATCH.
- box_prep12.sh (logs/box_prep12.log, 11:46 to 11:47 UTC): the first look (logs/box_first_look_cf-528-l10-from80k.txt: disk write
  942 MB/s, read 425 MB/s, random 64 KB 145 MB/s); the init file on the box: /workspace/init/<λ=1/10 run>_80k.pth, size
  1,527,213, md5 03d464fd (= S3 = elisa = the brief), 11:46:56 UTC; the 8 test files in /workspace/runner12 (the same md5 on both
  sides); measure12.sh and gpu_tests12.sh started at 11:47:12 UTC.
- The cost before the trainer (start12.sh, 11:51:45 UTC): so far 0.18 USD (0.17 h at 1.0719 USD/h), the rest 9.05 h (trainer
  2.89 h, 5 heads x 1.15 h, the last scores 0.25 h, the end 0.15 h): **9.88 USD at the end** (limit 11.5). The credit gate of
  the trainer (the brief): credit 33.40 - (2.89 + 0.25 + 0.15) h x 2.5889 USD/h (the larger of 2.57 and this box 1.0719 + the
  other boxes 1.5170: cf-528-l100-from80k of runner11 1.0452 and llm-rl-8-rl-generation 0.4718) = 24.89 USD >= 3.0: START
  (logs/balance_before_trainer.txt).
- GPU tests of the run tree (gpu_tests12.sh, GPU 0, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed,
  test_lambda 14 passed (rc 0 each).
- The stream test (box/measure12.sh, logs/measure12.log, CPU only, no token): 1. stream_hash.py, 300 batches: **the 30 hashes =
  hash_box.txt of cf-528j**, 10.79 batches/s after batch 10. 2. The stream path of the run folder: la_stream_hash.py 30 of 30
  trainer batches = hash_box.txt of cf-528j, head_check7.py 20 of 20 head batches = head_hash_default.txt of cf-528j.
- The run folder on the box: md5 of the tree 5be2aa52b785656afd2ba76992d641cd on both sides.
- Args check on the box (logs/args_check_lambda10_from80k_box.txt): PASS, the same lines as on elisa (check_init accepts the file).

## Run

- 11:52:26 UTC: QUEUE START (jobs12.py PID 7811). 11:53:20 UTC: TRAINER START (supervise.sh 7889, trainer PID 7934, through
  train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_DEVICES=0,
  HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda10_from80k. "Hub token: no" (run.sh).
- The first CSV rows (logs/start_checks_lambda10_from80k.txt): train.log has "starts at step 0 from the weights of
  /workspace/init/<λ=1/10 run>_80k.pth". Rows 1 to 5: loss = 9 x l_align + the 4 SIGReg terms, max relative gap 3.11e-08.
  **Step 1: l_align 0.5906 (< 0.90), sigreg_e 2.190 (< 6)**, sigreg_t 2.528, sigreg_batch 9.815, sigreg_residual 10.843, loss
  30.691.
- Rows 1 to 1,200 against the last 1,000 steps of λ=1/10 (logs/start_rows_against_lambda10.txt): the mean l_align 0.5792 (λ=1/10
  0.5780), sigreg_e 2.526 (2.499), sigreg_t 2.393 (2.392), sigreg_batch 7.69 (7.58), sigreg_residual 8.95 (8.73), loss 26.77
  (26.41). No row is NaN or inf.
- 7.9 to 8.0 steps/s at the start. The puller (pull12.sh, from 11:54:35 UTC): the 0k pair and the 1k save on elisa and in S3 at
  11:57 UTC (md5 = box; ls on elisa and the S3 list: the same sizes, 1,528,781 and 3,074,213 bytes).
- From 11:55:53 UTC on elisa: credit_gate12.sh (it waits for the 80k save of the trainer) and end12.sh (it waits for QUEUE END).
- The orchestrator got the box, the price and the trainer start (11:56 UTC).
- Heartbeats (jobs12.log): 12:02 UTC step 3,861 (7.56 steps/s), 12:52 UTC step 27,400 (7.93), 13:42 UTC step 51,200 (8.18), 0
  failed range reads. No stop of cf-528-l10-from80k. The credit: 28.28 USD at 13:50 UTC.
- 14:44:05 UTC: the trainer ends with code 0 after step 80,000 (it wrote the 80k and final pairs). **TRAINER END** 14:45:25 UTC
  (jobs12.py): 2.87 h. The losses CSV (logs/trainer_end_check.txt): 80,000 rows, steps 1 to 80,000 with no gap, 0 NaN or inf;
  loss = 9 x l_align + the 4 SIGReg terms on each row (largest relative gap 1.38e-07). Step 80,000: l_align 0.5552, sigreg_e
  2.033, sigreg_t 2.456, sigreg_batch 5.358, sigreg_residual 6.067, loss 20.910. The mean of the last 1,000 rows (λ=1/10, its
  last 1,000 rows): l_align 0.5389 (0.5780), sigreg_e 2.459 (2.499), sigreg_t 2.152 (2.392), sigreg_batch 7.018 (7.582),
  sigreg_residual 8.362 (8.732), loss 24.841 (26.407).
- The saves on elisa and in S3: 0k, 1k, 5k, 10k, ..., 80k, final (38 of 38 files, md5 = box, 0 copy problems).
- 14:44:37 UTC: CREDIT GATE 80k: credit 25.94 USD; time 1.57 h (0.02 h the end of the trainer, 1.15 h this head, 0.25 h, 0.15 h);
  rate 2.5889 USD/h (the larger of 2.57 and this box 1.0719 + the other boxes 1.5170); 25.94 - 1.57 x 2.5889 = 21.88 USD >= 3.0:
  START. No idle time: the file came before the trainer end.
- 14:45:25 UTC: HEAD GUARD 80k (so far 3.28 USD, 5 heads left x 1.15 h, total at the end 9.89 USD <= 11.5: start), **HEAD START
  80k** (follow_heads.sh 33474, train_head.py 33495, 22.8 GB on GPU 0). head_saves12.sh from 14:46:48 UTC (heads/checkpoints/
  existed on the box). Tonk: the GPU booking with the PIDs of the head phase (logs/tonk_gpu_cf-528-l10-from80k_0_heads.txt).
- The 80k head runs at 2.6 to 3.7 steps/s (runner11: 3.2 to 4.4 steps/s on its box), 0 failed range reads, train_head.py at 220 %
  CPU, 24.8 GB on GPU 0. The same code and stream on another box (4,399 Mbps here, 5,146 Mbps on cf-528-l100-from80k). Thus about
  1.30 h for each head in place of 1.15 h. The forecast at 15:45 UTC: about 10.7 USD at the end (limit 11.5). The cost guard of
  jobs12.py stops the heads if the wall time of a head goes above about 1.49 h.
- The heads (jobs12.log, HEAD START to HEAD END; the loss at step 15,000):

  | Stop | Step of the training | Head | Wall time | Loss at 15,000 |
  |---|---|---|---|---|
  | 80k | 160k | 14:45:25 to 16:02:29 UTC | 1.28 h | 0.1783 |
  | 60k | 140k | 16:02:29 to 17:12:32 UTC | 1.17 h | 0.1827 |
  | 40k | 120k | 17:12:32 to 18:21:35 UTC | 1.15 h | 0.1850 |
  | 20k | 100k | 18:21:35 to 19:29:39 UTC | 1.13 h | 0.1820 |
  | 10k | 90k | 19:29:39 to 20:37:42 UTC | 1.13 h | 0.1786 |

  The 3 scores of a stop ran next to the next head (the score slot), and those of 10k after the last head (2 at once).
- The credit gates (credit_gate12.sh, at step 14,000 of the head before) and the cost guards (jobs12.py, at the head start):

  | Head | Gate (UTC) | Credit | Time | Rate | Value (>= 3.0) | Guard: so far, total at the end (<= 11.5) |
  |---|---|---|---|---|---|---|
  | 80k | 14:44:37 | 25.94 USD | 1.57 h | 2.5889 USD/h | 21.88 USD | 3.28 USD, 9.89 USD |
  | 60k | 15:57:49 | 22.75 USD | 1.65 h | 2.5889 USD/h | 18.48 USD | 4.66 USD, 10.57 USD |
  | 40k | 17:07:43 | 20.47 USD | 1.76 h | 2.5700 USD/h | 15.95 USD | 5.91 USD, 10.06 USD |
  | 20k | 18:16:28 | 18.69 USD | 1.64 h | 2.5700 USD/h | 14.48 USD | 7.15 USD, 10.01 USD |
  | 10k | 19:25:47 | 16.94 USD | 1.62 h | 2.5700 USD/h | 12.78 USD | 8.36 USD, 10.01 USD |

  From the 40k gate, the rate is the floor 2.57 USD/h: cf-528-l100-from80k of runner11 was destroyed (the other boxes 0.4718 USD/h).
  Each head started at the end of the head before it: no wait for a gate.
- 20:46:42 UTC: RUN END (heads done 10k 20k 40k 60k 80k; scores ok 15 of 15) and QUEUE END.
- The scores (score code 33e5df3d, GM-MASE / GM-CRPS, 97 configs), sent to the orchestrator as they came (logs/scores_sent.tsv):

  | Step | 32,768 | 8,192 | 1,024 |
  |---|---|---|---|
  | 80k (λ=1/10, the start) | 1.4665 / 1.0147 | 1.4467 / 0.9970 | 1.4431 / 0.9791 |
  | 90k | 1.4744 / 1.0182 | 1.4408 / 0.9939 | 1.4466 / 0.9852 |
  | 100k | 1.4988 / 1.0306 | 1.4714 / 1.0100 | 1.4669 / 1.0018 |
  | 120k | 1.5235 / 1.0438 | 1.4970 / 1.0237 | 1.4726 / 0.9930 |
  | 140k | 1.4996 / 1.0227 | 1.4553 / 0.9988 | 1.4403 / 0.9809 |
  | 160k | 1.4697 / 1.0048 | 1.4415 / 0.9882 | 1.4250 / 0.9781 |

## The end

- end12.sh (logs/end12.log): END CHECK 1 at 20:46:59 UTC (QUEUE END, 5 heads, 15 of 15 scores ok). PULL END at 20:48:11 UTC: 219
  files on elisa, 0 mismatch (md5_check.txt); 48 .pth files on elisa and 48 in S3 (19 trainer pairs: 0k, 1k, 5k, 10k, ..., 80k,
  final; 5 final head pairs). audit_s3.py: 48 files of md5_record.tsv, 0 problems (logs/audit_s3_lambda10_from80k.txt).
  fetch_box_logs12.sh: 15 files, 0 mismatch. The final pair of the trainer to
  cf-528/permanent/<run>_160k_final.pth and _160k_final_optimizer.pth (md5 = md5_record.tsv).
- 20:49:12 UTC: **BOX DESTROYED** (vastrun-destroy 68955987 cf-528-l10-from80k, rc 0; logs/destroy_cf-528-l10-from80k.log):
  uptime 9 h 7 min, spent 9.78 USD. vastrun-status: no row 68955987. Tonk: the GPU booking and the machine retracted (0 entries of
  cf-528-l10-from80k left).
- head_saves12.sh: the 30 numbered head saves (5k, 10k and 15k of each head, with their optimizer files) on elisa in
  runner12/head_saves/, the same md5 as the box at 20:43:39 UTC. Stopped by its PID after the destroy (it waits for the box).
- **The cost: 9.78 USD** (9 h 7 min at 1.0719 USD/h, no stop of the box, no resume; the limit was 11.5 USD). The credit: 34.13 USD
  at 11:28 UTC (before the rent), 14.78 USD at 20:49 UTC (after the destroy; logs/balance_after.txt). The drop also has the other
  boxes of the account.
- Not used: resume12.sh, start12r.sh and tools/edit_start12r.py (the box did not stop). They stay in runner12/ on elisa, not in
  the commit (as the resume scripts of runner11).
