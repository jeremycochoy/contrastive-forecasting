# Runner notes: RSphere λ=1/100 from its 80k save to 160k on cf-528-l100-from80k (run_brief_lambda100_from80k.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run11/run_brief_lambda100_from80k.md (2026-12-30 07:0x UTC). Orchestrator:
SendMessage to `orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, each score, the cost).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| lambda100_from80k | <λ=1/100 run>_from80k_seed2_d2z80k | c2d3a0da (git archive) | rsphere_lambda100_from80k.env of 04461c95 | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

<λ=1/100 run> = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.

The run: `rsphere_lambda100.env` with `--seed 2` and `--init-from` the 80k save of λ=1/100. `--init-from` gives a new AdamW, new
rates (a new D2Z of 80k steps) and a new stream. Step k of this run is step 80,000 + k of the training. The loss is that of
λ=1/100: 0.01 x the 4 SIGReg terms + 0.99 x l_align (--lambda 0.01). No grad clip (the resolved grad_clip is 0.0). The trainer
and the heads read the Hub stream, with no token (HF_HUB_DISABLE_IMPLICIT_TOKEN=1). The scripts are those of runner10 with the
names of runner11, and the changes below.

## Before the box (elisa)

- The init file: <λ=1/100 run>_80k.pth of s3://model.artifacts/manual/cf_runs/cf-528/<λ=1/100 run>/ckpt/ (the save of the
  scored 80k head of λ=1/100: its heads/80k.done). S3: size 1,527,493, ETag 97db15303efccd7926c64664c0b8b7e1. The download to
  runner11/init/: md5 97db1530 = md5_record.tsv of λ=1/100 = the brief, and the same bytes as the elisa file of
  cf-528/<λ=1/100 run>/checkpoints/ (logs/init_file_md5.txt).
- The code folder: /home/jupyter/cf_runs/cf-528/code_c2d3a0da of runner8 (tree md5 61cde1ab98b3b9901da7965522ccbd0e).
- Args check (args_check11.py = args_check10.py with ALLOWED for lambda100_from80k and a check of the resolved grad_clip,
  logs/args_check_lambda100_from80k_elisa.txt): PASS. Against rsphere_lambda100.env of 04461c95 (logs/rsphere_lambda100_04461c95.env
  = the file of runner8), both read by c2d3a0da: only init_from (None to /workspace/init/<λ=1/100 run>_80k.pth), run_name and seed
  (1 to 2) differ, 79 args equal, grad_clip 0.0 (no clip). No part 2 (the reference has the code of the new run). Part 3: 369,611
  parameters, the arch_config of the init file = that of the model. Part 4: train.check_init (CPU, --compile false) accepts the
  init file.
- Run folder (make_run11.sh, logs/make_run11_lambda100_from80k.log, /home/jupyter/cf_runs/cf-528/box_run11/): the base is the run
  folder of runner8 (box_run8/<λ=1/100 run>/: its run.env and score.env = those of results/<λ=1/100 run>/). The 7 scripts,
  score.env, head_lookahead.py (256a4c1c) and train_lookahead.py (d70738ca): unchanged. run.env: RUN and FLAGS of
  rsphere_lambda100_from80k.env of 04461c95, STOPS 10 20 40 60 80, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda100_from80k.
  The FLAGS against those of runner8: --seed 2, --init-from, the run name.
- The queue (jobs11.py, jobs11.json): jobs10.py with one change, a credit gate. The brief: "If the credit can go below 3 USD
  before the last score, do not start the next head". A head of stop k starts only when heads/<k>k.credit_go exists, and the
  heads go in the strict order 80k, 60k, 40k, 20k, 10k. credit_heads11.sh (elisa) reads the credit before each head (at the 80k
  save of the trainer, then at step 14,000 of each head). It writes the file at a forecast of 3 USD or more at the last score.
  Below 3 USD: the event CREDIT LOW, no file, a new read each 5 min. Limit of the cost guard: 11.5 USD. Tests on elisa
  (test_jobs11/make_fake11.sh, logs/test_jobs11_case_*.txt): case a (all files: the trainer alone, the 5 heads in the order, at
  most one score next to a head, 15 of 15 scores, QUEUE END), case b (limit 0: NO MORE HEADS, the files HOLD and heads_stopped,
  no head, no queue end), case c (the 80k file only, then one file each 15 s: each head waits with one event HEAD WAIT, and
  starts within 1 s of its file, 15 of 15 scores, QUEUE END).

## Box

- offers11.py (logs/offers_first.txt at 07:09:38 UTC): 3 offers. A new search before the rent (logs/offers_before_rent.txt,
  07:09:54 UTC): 58925174 (host 220936, machine 129526, Maryland, 5,046 Mbps, reliability 0.9979), 0.9600 + disk 0.0185 = 0.9785
  USD/h, the cheapest.
- The rent of 58925174 (07:09:58 UTC, logs/rent_cf-528-l100-from80k.log): the create gave contract 68916242 with "success":
  False, then boot.wait_for_boot: "preempted" (intended_status stopped). No ssh, no data. vastrun-destroy refused it (no owner
  marker: rent11.sh ends before vastrun-rename), thus `vastrun-destroy --force 68916242` (my own contract: the label, the image and
  the GPU of my create). Spent 0.02 USD (logs/destroy_68916242_preempted.log).
- A new search (logs/offers_before_rent2.txt, 07:11:29 UTC): 1 offer, 65896895 (host 220936, machine 90897, Maryland, 5,146 Mbps,
  reliability 0.9908), 1.0267 + disk 0.0185 = 1.0452 USD/h.
- cf-528-l100-from80k = vast 68916491 (rent11.sh): on demand (is_bid False, dph_total 1.04519), 1 x RTX 5090 (32,607 MiB), AMD
  EPYC 9115 (12 CPUs, a VM), 62 GB RAM, disk 100 GB, driver 580.178.04, CUDA 13.0 (logs/status_cf-528-l100-from80k.txt). Image
  pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40017 root@131.226.219.5. Rented 07:11:35 UTC, ssh at 07:13:47 UTC. Credit
  15.60 USD at 07:09:38 UTC (logs/balance_before.txt), llm-rl-8-rl-generation at 0.4718 USD/h on the account.
- First look (box/first_look.sh, logs/box_first_look_cf-528-l100-from80k.txt): disk write 880 MB/s, read 414 MB/s, random 64 KB
  2,082 IO/s.
- Tonk (logs/tonk_*_cf-528-l100-from80k*.txt, tonk.env): machine cf-528-l100-from80k
  did:key:z6Mk7o97uBwQ1wnnhsoJEJHKkbUmbtZ6VRQBK7fNEWKYhnrc, gpu-booking GPU 0 did:key:z6Mk9TdzA9m8t3t1uPCjU1WquqK1k8w1p3mG2E8tj3rzeEqi.

## Before the trainer (cf-528-l100-from80k)

- setup_box11.sh (logs/setup_box11.log, 07:14 to 07:16 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches),
  setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_c2d3a0da
  61cde1ab... (the trainer and the heads), /workspace/code_33e5df3d 4045c5bf525f603d15093bdd087b6c3a (the scores): MATCH.
- The init file on the box (logs/init_file_md5.txt): /workspace/init/<λ=1/100 run>_80k.pth, size 1,527,493, md5 97db1530 (= S3 =
  elisa = the brief), 07:15:25 UTC.
- The stream test (box/measure11.sh = measure10.sh, logs/measure11.log, 07:16:42 to 07:18 UTC, CPU only, no token):
  1. stream_hash.py (md5 bcf7d7f4), 300 batches: **the 30 hashes = hash_box.txt of cf-528j**, 9.97 batches/s after batch 10.
  2. The stream path of the run folder (head_lookahead.py 256a4c1c): la_stream_hash.py 30 of 30 trainer batches = hash_box.txt of
     cf-528j, head_check7.py 20 of 20 head batches = head_hash_default.txt of cf-528j.
- GPU tests of the run tree (gpu_tests11.sh = gpu_tests10.sh, GPU 0, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/
  gpu_tests_c2d3a0da, 07:17:01 to 07:21 UTC, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed,
  test_lambda 14 passed (rc 0 each).
- The cost before the trainer (start11.sh, 07:21:30 UTC): so far 0.19 USD (0.02 USD of 68916242 + 0.17 h), the rest 9.05 h
  (trainer 2.89 h, 5 heads x 1.15 h, the last scores 0.25 h, the end 0.15 h): **9.65 USD at the end** (limit 11.5). Credit 15.37
  USD, 1.87 USD forecast at the last score: the event CREDIT LOW (logs/balance_before_trainer.txt). The trainer starts (the rule
  of the brief is for the heads), and the orchestrator got the numbers.
- Args check on the box (logs/args_check_lambda100_from80k_box.txt): PASS, the same lines as on elisa (check_init accepts the file).
- The run folder on the box: md5 of the tree 22a0e25197671ed320afc2658dc7fc96 on both sides.

## Run

- 07:22:12 UTC: QUEUE START (jobs11.py PID 7780), then the file go. 07:23:07 UTC: **TRAINER START** (supervise.sh 7856, trainer PID
  7901, through train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_
  DEVICES=0, HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda100_from80k. "Hub token: no" (run.sh).
- The first CSV rows (logs/start_checks_lambda100_from80k.txt): train.log has "starts at step 0 from the weights of
  /workspace/init/<λ=1/100 run>_80k.pth". Rows 1 to 5: loss = 0.01 x the 4 SIGReg terms + 0.99 x l_align, max relative gap
  8.37e-08. **Step 1: l_align 0.1513 (< 0.30), sigreg_e 2.261 (< 6)**, sigreg_t 4.824, sigreg_batch 12.729, sigreg_residual 18.511,
  loss 0.5331.
- Rows 1 to 1,183 against the last 1,000 steps of λ=1/100 (logs/start_rows_against_lambda100.txt): the mean l_align 0.1546 (λ=1/100
  0.1550), sigreg_e 2.69 (2.66), sigreg_t 5.04 (5.05), sigreg_batch 10.74 (10.62), sigreg_residual 17.20 (17.06), loss 0.510
  (0.507). No row is NaN or inf.
- 7.6 to 8.4 steps/s (the heartbeats of jobs11.log), 0 failed range reads. The puller (pull11.sh = pull10.sh): each save on elisa
  and in S3 (md5 = box by ls and md5sum on both sides, S3 size and ETag = elisa).
- 10:0x UTC, the orchestrator (a message to the runner): a new credit gate in place of the gate of the brief. "Start the head
  only if: credit now - (wall time of the last head, or 1.15 h before the first head, + 0.25 h for its 3 scores + 0.15 h for the
  end) x 1.517 USD/h >= 3.0 USD", and "If the 10k head does not pass, do not wait. Do the end". credit_gate11.sh (from 10:02:59
  UTC) replaces credit_heads11.sh (stopped by its PID): the read at step 14,000 of the head before, with the rest of that head in
  the time, the rate max(1.517, this box + the other boxes). A fail writes logs/heads_stopped (no HOLD): no more heads, the
  scores of the done heads, then the end.
- Heartbeats (jobs11.log): 07:42 UTC step 8,600 (7.92 steps/s), 08:22 UTC step 27,377 (8.09), 09:12 UTC step 51,000 (8.02), 10:12
  UTC step 78,600 (7.70), 0 failed range reads. No stop of cf-528-l100-from80k. The credit: 13.52 USD at 08:35 UTC, 11.85 USD at
  09:40 UTC (no top-up).
- 10:15:05 UTC: the trainer ends with code 0 after step 80,000 (it wrote the 80k and final pairs). stop_at.sh found the 80k pair at
  10:15:09 UTC, and its SIGTERM found no process. **TRAINER END** 10:16:12 UTC (jobs11.py): 2.87 h. The losses CSV
  (logs/trainer_end_check.txt): 80,000 rows, steps 1 to 80,000 with no gap, 0 NaN or inf. Step 80,000: l_align 0.1547, sigreg_e
  2.359, sigreg_t 4.136, sigreg_batch 8.361, sigreg_residual 14.671, loss 0.4484. The mean of the last 1,000 rows (λ=1/100, its
  last 1,000 rows): l_align 0.1514 (0.1550), sigreg_e 2.713 (2.656), sigreg_t 3.913 (5.047), sigreg_batch 10.088 (10.621),
  sigreg_residual 17.147 (17.063), loss 0.4885 (0.5073).
- The saves on elisa and in S3: 0k, 1k, 5k, 10k, ..., 80k, final (38 of 38 files, md5 = box, 0 copy problems).
- 10:15:37 UTC: the first start of credit_gate11.sh could not write heads/80k.credit_go (no folder heads/ on the box: follow_heads.sh
  makes it at the first head; the fake test of jobs11.py had the folder). HEAD WAIT 80k at 10:16:12 UTC. The runner stopped the
  script by its PID, added mkdir -p to its 2 writes, and started it again (10:17:09 UTC). 3 min of idle time (about 0.05 USD).
- 10:17:23 UTC: CREDIT GATE 80k: credit 10.94 USD; time 1.57 h (0.02 h the end of the trainer, 1.15 h this head, 0.25 h, 0.15 h);
  rate 1.5170 USD/h; 10.94 - 1.57 x 1.5170 = 8.56 USD >= 3.0: START.
- 10:18:12 UTC: HEAD GUARD 80k (so far 3.27 USD, 5 heads left x 1.15 h, total at the end 9.71 USD <= 11.5: start), **HEAD START
  80k** (follow_heads.sh 26513, train_head.py 26534, 24.8 GB on GPU 0). head_saves11.sh and end11.sh from 10:19:25 UTC.
- 11:19:13 UTC: CREDIT GATE 60k (at step 14,000 of the 80k head): credit 34.37 USD (the top-up of the user is on the account);
  time 1.63 h (0.08 h the rest of the 80k head, 1.15 h this head, 0.25 h, 0.15 h); 34.37 - 1.63 x 1.5170 = 31.90 USD >= 3.0: START.
- 11:24:15 UTC: **HEAD END 80k** (loss 0.1607 at step 15,000, 3.87 steps/s, 1.09 h). The head pair on elisa and in S3 (md5 = box:
  c40564d6..., 505fa7b6...). HEAD GUARD 60k (so far 4.42 USD, 4 heads left x 1.09 h, total at the end 9.39 USD <= 11.5: start), HEAD
  START 60k, SCORE START 80k ts (slot 1).
- The chain of the 80k scores: the 80k head loaded checkpoints/<run>_80k.pth (md5 99ba952b... on the box = md5_record.tsv = the
  elisa file, written 10:15:02 UTC, before the head start). Each score loaded --head heads/checkpoints/<run>_80k_resblock_final.pth
  (md5 c40564d6, = elisa).
- The 80k scores (stop 80k of this run = step 160k), at once as they came: 32,768: GM-MASE 1.3653, GM-CRPS 0.9415 (λ=1/100 at 80k:
  1.3189, 0.9139), 11:35:15 UTC; 8,192: 1.3461, 0.9294 (1.3104, 0.9072), 11:41:16 UTC; 1,024: 1.4280, 0.9767 (1.3534, 0.9223),
  11:46:16 UTC.
- 11:2x UTC, the orchestrator: runner12 rents a second box for RSphere λ=1/10 from 80k (not my box), and commits on the same
  branch and worktree: git fetch before the commit.
- 12:30:40 UTC: CREDIT GATE 40k: credit 31.73 USD; time 1.57 h (0.08 h the rest of the 60k head, 1.09 h the wall time of the 80k
  head, 0.25 h, 0.15 h); rate 2.5889 USD/h (this box 1.0452 + the other boxes 1.5437: llm-rl#8 and the box of runner12);
  31.73 - 1.57 x 2.5889 = 27.66 USD >= 3.0: START.
- 12:35:18 UTC: **HEAD END 60k** (loss 0.1576 at step 15,000, 3.29 steps/s, 1.18 h). HEAD GUARD 40k (so far 5.66 USD, 3 heads left x
  1.18 h, total at the end 9.78 USD <= 11.5: start), HEAD START 40k. The 60k scores (step 140k): 32,768: GM-MASE 1.3353, GM-CRPS
  0.9253, 12:46:19 UTC; 8,192: 1.2984, 0.8994, 12:52:19 UTC; 1,024: 1.3468, 0.9316, 12:57:19 UTC.
- 13:41:34 UTC: CREDIT GATE 20k: credit 28.66 USD; time 1.67 h (0.09 h the rest of the 40k head, 1.18 h the wall time of the 60k
  head, 0.25 h, 0.15 h); rate 2.5889 USD/h; 28.66 - 1.67 x 2.5889 = 24.34 USD >= 3.0: START.
- 13:46:22 UTC: **HEAD END 40k** (loss 0.1616 at step 15,000, 3.89 steps/s, 1.17 h). HEAD GUARD 20k (so far 6.90 USD, 2 heads left x
  1.17 h, total at the end 9.77 USD <= 11.5: start), HEAD START 20k. The 40k scores (step 120k): 32,768: GM-MASE 1.3791, GM-CRPS
  0.9675, 13:57:22 UTC; 8,192: 1.3554, 0.9452, 14:02:22 UTC; 1,024: 1.3938, 0.9630, 14:07:23 UTC.
- 14:56:11 UTC: CREDIT GATE 10k: credit 25.43 USD; time 1.66 h (0.09 h the rest of the 20k head, 1.17 h the wall time of the 40k
  head, 0.25 h, 0.15 h); rate 2.5889 USD/h; 25.43 - 1.66 x 2.5889 = 21.13 USD >= 3.0: START. Thus the 5 heads passed the gate.
- 15:00:25 UTC: **HEAD END 20k** (loss 0.1600 at step 15,000, 3.71 steps/s, 1.23 h). HEAD GUARD 10k (so far 8.19 USD, 1 head left x
  1.23 h, total at the end 9.90 USD <= 11.5: start), HEAD START 10k. The 20k scores (step 100k): 32,768: GM-MASE 1.3388, GM-CRPS
  0.9312, 15:11:26 UTC; 8,192: 1.3279, 0.9189, 15:17:26 UTC; 1,024: 1.3625, 0.9298, 15:22:26 UTC.
- 16:11:29 UTC: **HEAD END 10k** (loss 0.1618 at step 15,000, 3.80 steps/s, 1.18 h, 0 failed range reads). The 10k scores (step 90k),
  2 at once (no head): 8,192: GM-MASE 1.3266, GM-CRPS 0.9189, 16:16:29 UTC; 32,768: 1.3361, 0.9322, 16:19:29 UTC; 1,024: 1.3447,
  0.9220, 16:20:29 UTC.
- 16:20:29 UTC: RUN END (heads 10k 20k 40k 60k 80k, scores ok 15 of 15) and QUEUE END. No stop of the box, no resume, no HOLD.
- end11.sh (logs/end11.log): END CHECK 1 at 16:20:57 UTC, PULL END: 219 files on elisa, 0 mismatch, 48 .pth files on elisa and in
  S3, audit_s3.py 48 of 48 files, 0 problems (logs/audit_s3_lambda100_from80k.txt), fetch_box_logs11.sh 15 files, 0 mismatch, the
  final pair in cf-528/permanent/ (<run>_160k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv). 16:22:26 UTC:
  vastrun-destroy 68916491 cf-528-l100-from80k, rc 0 (logs/destroy_cf-528-l100-from80k.log): uptime 9 h 10 min, spent 9.59 USD.
  Tonk: the GPU booking and the machine retracted (0 left). head_saves11.sh: 30 files in runner11/head_saves/ (the 5k, 10k and
  15k pairs of the 5 heads, md5 = box), it slept after the destroy, thus the runner ended it by its PID.
- **The cost of the run: 9.61 USD** (cf-528-l100-from80k, 9 h 10 min on demand at 1.0452 USD/h = 9.59 USD, and 68916242 0.02 USD;
  the limit of the orchestrator: 11.5 USD). The credit: 15.60 USD at 07:09:38 UTC (before the rent), 15.37 USD before the trainer,
  10.94 USD at the 80k gate, 34.37 USD at the 60k gate (after the top-up of the user), 25.43 USD at the 10k gate, 21.69 USD at
  16:22:26 UTC (logs/balance_*.txt). llm-rl-8 (0.4718 USD/h) and the box of runner12 also spent from it.
- Messages to the orchestrator: the box and its price, the trainer start, the trainer end and the 80k gate, the 80k head end and the
  top-up, the 15 scores (one message each), the destroy and the cost.

## The scores

GM-MASE / GM-CRPS, 97 configs (results/<run>/scores.csv). Stop k of this run is step 80,000 + k of the training. λ=1/100 at 80k
(the start of this run): 1.3189 / 0.9139 (32,768), 1.3104 / 0.9072 (8,192), 1.3534 / 0.9223 (1,024).

| Step of the training | Stop | 32,768 | 8,192 | 1,024 |
|---|---|---|---|---|
| 90k | 10k | 1.3361 / 0.9322 | 1.3266 / 0.9189 | 1.3447 / 0.9220 |
| 100k | 20k | 1.3388 / 0.9312 | 1.3279 / 0.9189 | 1.3625 / 0.9298 |
| 120k | 40k | 1.3791 / 0.9675 | 1.3554 / 0.9452 | 1.3938 / 0.9630 |
| 140k | 60k | 1.3353 / 0.9253 | 1.2984 / 0.8994 | 1.3468 / 0.9316 |
| 160k | 80k | 1.3653 / 0.9415 | 1.3461 / 0.9294 | 1.4280 / 0.9767 |

The head losses at step 15,000 (the same windows for each head): 80k 0.1607, 60k 0.1576, 40k 0.1616, 20k 0.1600, 10k 0.1618 (the
80k head of λ=1/100: 0.1572).

## The files

As runner10 (collect11.sh = collect10.sh with the names of runner11): few files, and only the main records stay as text.
- results/<run>/: scores.csv, run.env, score.env (text), <run>_losses.csv.gz, heads/<run>_<k>k_resblock_losses.csv.gz (5 heads),
  md5_record.tsv.gz, s3_record.tsv.gz, md5_check.txt.gz, eval.tar.gz (eval/<k>k/<label>_33e5df3d/: tries, end, score.log,
  summary.txt, all_results.csv of the 15 scores), logs.tar.gz (the logs of the run folder of the box), logs_box.tar.gz (the logs
  of the box outside the run folder), logs_elisa/start_checks_lambda100_from80k.txt, logs_elisa/args_check_lambda100_from80k_box.txt
  (text) and logs_elisa/records.tar.gz (the other records of this runner). Read a file with `zcat <f>.gz` or
  `tar -xzOf <f>.tar.gz <member>`.
- scripts/runner11/: RUNNER_NOTES.md, jobs11.json and box.env (text), and each other script of runner11 as <name>.gz
  (credit_gate11.sh included). The files of runner8 that runner11 used unchanged stay in scripts/runner8/: s3_put.py (b8602dcd),
  audit_s3.py (d59560ef), box/first_look.sh (0458ae70), box_files/stream_hash.py (bcf7d7f4), la_stream_hash.py (adef8769),
  head_check7.py (b28061d7), hash_box_cf-528j.txt (a5de7321), head_hash_default_cf-528j.txt (8807d7c5), run_files/head_lookahead.py
  (256a4c1c) and train_lookahead.py (d70738ca). start11r.sh and resume11.sh (for a stop of the box) did not run: they stay out of
  the commit.
