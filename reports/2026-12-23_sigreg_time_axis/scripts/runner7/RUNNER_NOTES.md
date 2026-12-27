# Runner notes: RSphere λ=1/10 on cf-528j (run_brief_lambda10.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run6/run_brief_lambda10.md (2026-12-27 10:0x UTC). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, each score, the forecasts).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| lambda10 | ..._noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k | 33e5df3d + cdn_fetch_33e5df3d.patch of 67d64ca2 | rsphere_lambda10.env of 95250ecc | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

The change of the brief: `--align-weight 2.25` in place of the default 10. Thus loss = 9 x l_align + sigreg_e + sigreg_t +
sigreg_batch + sigreg_residual (POOLED_WEIGHT 4 x 2.25), λ = 1/(1 + 9). No local copy of GiftEvalPretrain: the trainer and the
heads read the Hub stream, with no token (HF_HUB_DISABLE_IMPLICIT_TOKEN=1).

All scripts read box.env (rent7.sh writes it): ID, LABEL, B (user@host), P (port). The other scripts are those of runner6 with
the names of runner7, one GPU, and the changes below.

## Box

- offers7.py (logs/offers_first.txt, 10:06 UTC): 1 x RTX 5090, spot (`--type bid`), inet_down_cost 0, 4,000 Mbps or more, not CN,
  reliability 0.99 or more, disk 100 GB or more. 3 offers. Taken: offer 66662876 (machine 154853, California, 6,974 Mbps, min_bid
  0.4533), the fastest line (the orchestrator).
- cf-528j = vast 68303903, 1 x RTX 5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs, a VM), 62 GB RAM, disk 100 GB. Spot at the bid 0.52
  USD/h + disk 0.0185 USD/h = 0.5385 USD/h (vastrun-status: dph_total 0.5385). ssh -p 40020 root@131.226.222.89. Rented 10:06:40
  UTC, ssh at 10:08:50 UTC (rent7.sh: vastrun-forward create instance --disk 100 --bid_price 0.52, then vastrun-rename --force,
  which writes the owner marker: vastrun-bid reads it). Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. Credit 28.67 USD at
  10:06 UTC (logs/balance_before.txt; llm-rl-27-vllm of another session also ran on the account).
- First look (box/first_look.sh, logs/box_first_look_cf-528j.txt): disk write 927 MB/s, read 378 MB/s, random 64 KB 2,030 IO/s.
- Tonk (logs/tonk_*_cf-528j*.txt): machine cf-528j did:key:z6Mk77aGJvXUictLnnKjCtritC8B1LRxzrAT91Xp6cqG6dmp; gpu-booking GPU 0
  did:key:z6MkjYuRtkLXfgFswvqqrpVUWNNLR17YRtSBj3dRF5MX92L.
- Note: vastrun-bid reads the owner marker over SSH, thus it cannot raise the bid of a stopped (outbid) box. Fallback in that
  case: `vastrun-forward change bid <ID> --price <USD>` and a vastrun-kit issue (CLAUDE.md).

## Before the trainer

- setup_box7.sh (logs/setup_box7.log, 10:10 to 10:12 UTC): gcc; seed_gift_eval.sh (175 files, 1,522 MB, from the Hub with no
  token); setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 of the tree (the SUMS of setup_box6.sh) on
  elisa and on the box: /workspace/code_33e5df3d_cdn 86bb314cdc8c743f64d40d986cd4ae60 (the trainer and the heads),
  /workspace/code_33e5df3d 4045c5bf525f603d15093bdd087b6c3a (the scores: score.env of run 3b, unchanged; part 2 of the args check).
- The stream measurements on the box (10:12 to 10:27 UTC, CPU only, no token, box/measure7*.sh, logs/box/runner7/): batches/s
  after batch 10.

  | Test | Stream | Seed | Rate | MB/batch | Note |
  |---|---|---|---|---|---|
  | 1 stream_hash.py (trainer) | default | 1 | 4.72 | 21.9 | 18 of 30 hashes = hash_old.txt |
  | 2 head_stream.py | default | 20260722 | 1.16 | 103.0 | |
  | 3 head_stream.py | look-ahead 4 chunks, 32 threads | 20260722 | 3.09 | 104.1 | 20 of 20 hashes = test 2; second read of the chunks of test 2 |
  | 4 la_stream_hash.py (trainer) | look-ahead 4/32 | 1 | 13.30 | 22.3 | hashes = test 1; second read |
  | 5 stream_hash.py, tree 33e5df3d | default | 1 | 7.11 | 22.6 | 30 of 30 = test 1; second read |
  | 6 stream_hash.py, AVX2 paths | default | 1 | 12.24 | 22.4 | 30 of 30 = hash_old.txt; second read |
  | 7 rate7.py trainer | look-ahead 4/32 | 2 | 12.37 | 21.7 | new chunks |
  | 8 rate7.py head | look-ahead 4/32 | 20260801 | 2.90 | 105.8 | new chunks |
  | 9 rate7.py head | look-ahead 8/64 | 20260802 | 3.17 | 105.6 | new chunks |
  | 10 rate7.py head | look-ahead 4/32, pieces of 1 MB | 20260803 | 3.88 | 105.1 | new chunks |
  | 11 rate7.py head | look-ahead 8/64, pieces of 1 MB | 20260804 | 3.84 | 106.4 | new chunks |

  - A second read of the same chunks is faster (test 1: 4.72, test 6: 12.24, the same batches, the default stream), probably
    from the CDN cache. Thus the rates of tests 7 to 11 come from seeds that no other test read.
  - "Pieces": requests reads the body of each response in pieces of requests.models.CONTENT_CHUNK_SIZE (10,240 bytes by default).
    Pieces of 1 MB raised the head stream from 2.90 to 3.88 batches/s. More reads in flight (8/64) did not help.
- The hash mismatch of test 1 (the brief: the 30 hashes must equal hash_old.txt of elisa): first different line 3; 12 of 30
  lines differ (3 7 9 11 14 16 22 24 25 26 28 29), the others are equal. The 3 checks:
  1. Test 5: the plain tree 33e5df3d on the box gives the same 30 hashes as the CDN tree on the box. Thus the patch is neutral.
  2. Test 6: the CDN tree with the AVX2 paths (ATEN_CPU_CAPABILITY=avx2, MKL_ENABLE_INSTRUCTIONS=AVX2,
     NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL") gives the 30 hashes of elisa.
     Thus the AVX-512 CPU paths of the EPYC 9115 change the bits of some batches (as on cf-528i in runner6).
  3. Runs 3b (Ryzen 9 9950X) and c144 (EPYC 9334) also ran on AVX-512 CPUs.
  The orchestrator (10:3x UTC): accept the difference, do not force the AVX2 paths.
- The forecast (sent 10:28 UTC) and the decision of the orchestrator, plan C: TRAIN_LOOKAHEAD=4 and HEAD_LOOKAHEAD=4 (32
  threads), with reads in pieces of 1 MB. The heads in the order 80k, 40k, 10k, 20k, 60k, with a cost guard before each head (see
  the queue). The other plans: A (the brief as written, the default stream) about 21.6 h and 11.6 USD; B (the look-ahead, pieces
  of 10 KB) about 10.4 h and 5.6 USD; C about 8.9 h and 4.8 USD.
- run_files/head_lookahead.py (md5 520d4254): head_lookahead.py of cf-513s (282b0955) with one more setting in deepen():
  requests.models.CONTENT_CHUNK_SIZE = 1 MB (HEAD_READ_PIECE). run_files/train_lookahead.py: that of cf#513 (d70738ca), unchanged;
  it imports deepen() of the head_lookahead.py of the run folder, thus the trainer also reads in pieces of 1 MB.
- The hash check of plan C (head_check7.py and la_stream_hash.py with the head_lookahead.py of the run folder, logs/check_c.log):
  30 of 30 trainer batches = hash_box.txt (test 1), 20 of 20 head batches = head_hash_default.txt (test 2).
- GPU tests of the run tree (gpu_tests7.sh = gpu_tests6.sh, GPU 0, a compile cache of its own, 10:27 to 10:31 UTC,
  logs/gpu_tests/): test_kernels 128 passed, test_sigreg_residual 11 passed (rc 0 each).
- Run folder (make_run7.sh with HEAD_LA=4 TRAIN_LA=4 LA_FILE=run_files/head_lookahead.py, logs/make_run7_lambda10.log,
  /home/jupyter/cf_runs/cf-528/box_run7/): the 7 scripts and score.env of box_run/<run 3b>/ unchanged. run.env = the run.env of
  run 3b with RUN and FLAGS of rsphere_lambda10.env (no --data-root), CODE and HEAD_CODE /workspace/code_33e5df3d_cdn, HEAD_FLAGS
  without --data-root, no HF_HUB_OFFLINE, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HEAD_LOOKAHEAD=4, TRAIN_LOOKAHEAD=4,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda10. STOPS 10 20 40 60 80 and MAX_HEADS=2 are the lines of run 3b.
  md5 of the folder on both sides: 5eb141a8bd4ff8ba8854f1635e32ef06.
- Args check (args_check7.py = args_check6.py with ALLOWED for lambda10): PASS on elisa (logs/args_check_lambda10_elisa.txt) and
  on the box (logs/args_check_lambda10_box.txt). Against scripts/run3b.env of 33e5df3d: only align_weight (10 to 2.25) and
  run_name differ, 74 args equal; the code 33e5df3d_cdn against 33e5df3d: 76 keys in both, equal. 369,611 parameters.
- The queue (jobs7.py, jobs7.json): slot 0 = GPU 0 (the trainer, then the heads), slot 1 = a score-only slot on GPU 0. Changes
  against jobs6.py: a score slot starts no job while a trainer runs or waits (with its file go) on its GPU, and a trainer starts
  only when the other slots of its GPU are free (the brief: the trainer alone on GPU 0); ALARM NET only for a score job (the
  trainer and the heads read the Hub stream); the heartbeat counts the failed range reads; the heads in the order of
  "head_order"; the cost guard (head_guard): before each head, the USD so far + 0.5385 USD/h x (this head at the wall time of the
  earlier head, or for the first head 15,000 steps at 3.88 steps/s + 0.05 h; its 3 scores at the wall time of the scores of an
  earlier stop, or 0.42 h; 0.3 h for the last scores, the copies and the destroy). Above 4.9 USD: no more heads
  (logs/heads_stopped of the run folder). Tests on elisa (test_jobs7/make_fake.sh): case a (from scratch), case b (a done 10k
  head before the trainer: no score next to the trainer), case c (the head order and the guard: 3 heads, then NO MORE HEADS).

## Run

- 10:35:22 UTC: QUEUE START (jobs7.py pid 8486), then the file go. 10:36:17 UTC: TRAINER START (supervise.sh 8595, trainer PID
  8642, through train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_
  DEVICES=0, HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/lambda10. "Hub token: no" (run.sh).
- First 5 CSV rows (logs/start_checks_lambda10.txt): loss = 9 x l_align + the 4 SIGReg terms, max relative gap 6.24e-08.
- Step 1 against run 3b: l_align 1.939011 (run 3b 1.939024), sigreg_e 30.522316 (30.522316), sigreg_t 14.072216 (14.072208),
  sigreg_batch 14.226579 (14.226569), sigreg_residual 17.952858 (17.953035): max relative gap 9.88e-06 (not bit for bit). The
  loss 94.2251 = 154.3351 (run 3b) - 60.1100, and 31 x l_align = 60.1094. Thus only the weight of L_align changes.
- 10:39 UTC: 7.8 to 8.3 steps/s (ETA about 2.8 h), GPU 0 68 %, 6,792 MiB, the trainer process 500 % CPU, 0 failed range reads.
  The trainer of c144 (a local copy) ran at 9.8 steps/s: here the stream in the training process sets the rate.
- 10:39 UTC: the 0k pair on elisa and in S3 (md5 = box).
- Messages to the cf#528 orchestrator: the box and its price (10:09 UTC), the forecast (10:28 UTC), the trainer start (10:38 UTC).
- About 10:41 UTC: cf-528j stopped at about step 2,400 (vastrun-status: actual "exited", intended "stopped"; SSH refused). The
  cause: its machine 154853 went to another user (offer 66662876: rented, min_bid 0.933 USD/h, above the limit of 0.65 of the
  brief), thus no bid could get it back. wait7.sh saw it at 10:41:57 UTC (the line SPOT). Elisa and S3 had the 0k pair only; the
  1k pair stayed on the box.
- The cf#528 orchestrator (10:4x UTC): do not wait 20 min; destroy cf-528j now; start again from the start on a new box (a new
  start reads the same rows); a new rule: at a stop, move at once to the next offer and resume from the last save on elisa or
  in S3 (resume7.sh), and write the step of each resume here.
- 10:45:51 UTC: cf-528j destroyed (logs/cf-528j/destroy_cf-528j.log): `vastrun-destroy 68303903 cf-528j` refused ("no marker":
  the kit cannot read the marker of a stopped box), thus `--force`, after a check of the contract (rent7.sh), the label, the GPU,
  the image and the machine. Uptime 39 min, spent 0.35 USD. Tonk entries retracted (0 left). Its logs: logs/cf-528j/. Its elisa
  run folder (the 0k pair, the CSV of the first steps, the logs): cf-528j_run_folder/. The raw logs of tests 4 to 11 stayed on
  the box: logs/cf-528j/measure7_bcde_ssh_output.txt has their lines as the ssh commands printed them.
- The next offers (logs/offers_second.txt, 10:46 UTC): 60188315 and 66662894 were gone. The machines 154853, 151742, 110781 and
  129810 are of one host (220936, AMD EPYC 9115, California and Maryland), thus no offer of another host passed the filter.

## Run on cf-528k

- cf-528k = vast 68309432, offer 52002273, machine 151742, California, 6,331 Mbps, reliability 0.9982, min_bid 0.454. 1 x RTX
  5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs), 62 GB RAM. Spot at the bid 0.52 USD/h + disk = 0.5385 USD/h. ssh -p 40004
  root@131.226.222.123. Rented 10:47:01 UTC, ssh at 10:49:02 UTC (logs/rent_cf-528k.log). Credit 28.05 USD at 10:46:59 UTC.
  Tonk: machine did:key:z6MkBtGBsx1uQg3RkQBKEUygHXdZu84ZnBrXjLPQ6LMsifFR, gpu-booking GPU 0
  did:key:z6MkFpWg8wmqM57xc6piWFmKP7c6Xn3CqabjUpPAG8RxiCiJ.
- setup_box7.sh (10:49 to 10:51 UTC): GIFT-Eval md5 match, imports rc 0, both trees MATCH. GPU tests (10:52 to 10:55 UTC):
  test_kernels 128 passed, test_sigreg_residual 11 passed. Hash check of plan C (logs/check_c.log): 30 of 30 trainer batches =
  hash_box.txt of cf-528j, 20 of 20 head batches = head_hash_default.txt of cf-528j (the same CPU), 18 of 30 = hash_old.txt.
  No rate test (the orchestrator).
- start7.sh (logs/start7.log): run folder md5 5eb141a8 on both sides; ARGS CHECK PASS; 10:56:15 UTC QUEUE START (jobs7.py pid
  7100); 10:57:10 UTC TRAINER START from the start (supervise.sh 7176, trainer PID 7221). Rows 1 to 5: loss = 9 x l_align + the
  4 SIGReg terms, max relative gap 8.34e-08. Step 1 against run 3b: max relative gap 9.77e-06 (sigreg_residual 17.952860; on
  cf-528j 17.952858), loss = run 3b - 31 x l_align.
- The cost guard (jobs7.json): extra_usd 0.35 (cf-528j) + cf-528k from 10:47:01 UTC at 0.5385 USD/h, limit 4.9 USD.
- 10:58 UTC: 7.81 steps/s at step 400, GPU 0 81 %.
- 11:00 UTC: the "0k" pair (the save of step 250: --save-at 250,1000,166000) on elisa and in S3 (md5 = box; the S3 objects of
  cf-528j had the same names and now hold those of cf-528k). Against the 0k save of cf-528j (cf-528j_run_folder/): the same
  step, rows (hf_rows 13,250, synth_rows 1,500) and keys, but 67 of 72 tensors differ by up to 5.5e-06 (GPU arithmetic, as the
  gap of 1e-05 at step 1). Thus the 2 boxes read the same rows, not the same bits.
- About 11:04 UTC: cf-528k stopped at about step 3,300 (wait7.sh: the line SPOT at 11:04:14 UTC). Its machine 151742 went to
  another user. The runner saw the line at 11:14 UTC only (a probe of 10 min in the foreground blocked the session). Elisa and
  S3 had the 0k and 1k pairs (step 1,000). 11:14 UTC: cf-528k destroyed with --force after the identity check (uptime 27 min,
  spent 0.25 USD; logs/cf-528k/), Tonk entries retracted. Its elisa run folder: cf-528k_run_folder/.
- The offers (logs/offers_third.txt): with no download charge, only host 220936 (its other machines). The other spot RTX 5090
  hosts charge 2.67 to 53 USD/TB, and the stream reads about 10 TB.

## cf-528l (stopped after 3 min)

- cf-528l = vast 68313822, offer 66662883, machine 154855, California, spot 0.5385 USD/h, rented 11:15:20 UTC. It stopped at
  about 11:18 UTC, during setup_box7.sh ("Connection closed by remote host"; logs/cf-528l/setup_box7.log): its machine went on
  demand to another user (0.9467 USD/h). Destroyed with --force after the identity check (uptime 4 min, spent 0.04 USD), Tonk
  entries retracted (logs/cf-528l/).
- The cf#528 orchestrator (11:2x UTC): at the next stop, an on-demand box of host 220936 (no stop), with the trainer from step 0
  (a new start keeps the rows of run 3b; a resume reads new rows); a head after a stop resumes from its newest save; a watcher of
  each 2 min (watch7.sh). Then, after the forecast of the runner (the guard formula: 5.34 USD for the 80k head on demand): "run
  the 80k head and its 3 scores on this on-demand box, right after the trainer. Run no other head", the 3 scores at the same
  time, a target total of about 5.0 USD.

## Run on cf-528m (on demand)

- cf-528m = vast 68314678, offer 65896911 (logs/offers_ondemand.txt: the cheapest on-demand offer of host 220936 with no
  download charge), machine 154988, California, 7,625 Mbps, reliability 0.9924. On demand: 0.9467 USD/h + disk 0.0185 USD/h =
  0.9652 USD/h (vastrun-status: is_bid False). rent7.sh with BID ondemand (no --bid_price). ssh -p 40033 root@131.226.222.77.
  Rented 11:21:06 UTC, ssh at 11:23:04 UTC. Credit 27.63 USD at 11:21:05 UTC. 1 x RTX 5090, AMD EPYC 9115 (12 CPUs), 62 GB RAM.
  Tonk: machine did:key:z6MkAMeuHeC4aFmB3zCsuzzMP5h1Ap1saQgqie63gVGkdWvE, gpu-booking GPU 0
  did:key:z6MkHJWQD6Ud2zqRPe9tb3UX4xQAqzVt5igMnEWGNQnJSkuA.
- setup_box7.sh (11:24 to 11:26 UTC): GIFT-Eval md5 match, imports rc 0, both trees MATCH. Hash check of plan C (logs/check_c.log):
  30 of 30 trainer batches = hash_box.txt, 20 of 20 head batches = head_hash_default.txt (both of cf-528j), 18 of 30 =
  hash_old.txt. watch7.sh: ssh each 120 s, BOX DOWN after 2 failed tries (logs/watch7.log).
- The queue (jobs7.json of cf-528m): the stops of the run [80] (the 80k head only; the trainer still writes and the puller still
  copies the saves of 10k, 20k, 40k and 60k, for a later box), 3 slots on GPU 0 (slot 0: the trainer, then the head; slots 1
  and 2: scores only), thus the 3 scores of 80k at the same time. The guard: extra_usd 0.64 (cf-528j 0.35, cf-528k 0.25, cf-528l
  0.04) + cf-528m from 11:21:06 UTC at 0.9652 USD/h, limit 6.0 USD (only a net against a fault: the orchestrator allowed the
  80k head). Test on elisa: test_jobs7/case_d (the trainer, the 80k head, then the 3 scores at once; 3 of 3).
- start7.sh (logs/start7.log): run folder md5 5eb141a8 on both sides; ARGS CHECK PASS; 11:30:52 UTC QUEUE START (jobs7.py pid 7136);
  11:31:47 UTC TRAINER START from step 0 (supervise.sh 7212, trainer PID 7257). Rows 1 to 5: loss = 9 x l_align + the 4 SIGReg
  terms (max relative gap 7.73e-08). Step 1 against run 3b: max relative gap 9.88e-06, loss = run 3b - 31 x l_align.
- 12:50:30 UTC: end7.sh starts (logs/end7.log): it waits for QUEUE END. Dry runs before: audit_s3.py 18 of 18 files, 0 problems
  (logs/audit_s3_lambda10_dry.txt); fetch_box_logs7.sh 11 files, 0 mismatch (logs/box/md5_check_box_logs_dry.txt).
- 13:3x UTC, the cf#528 orchestrator (the user: "ok so score 80 then back in time." and "you can spend a few extra $. I'm good
  with it."): after the 80k head, the heads of 60k, 40k, 20k and 10k, one at a time, on cf-528m; the 3 scores of a stop next to
  the next head; a new limit of 10 USD in total. 13:31 UTC: jobs7.json of the box changed (atomic mv; jobs7.py reads it each
  minute, no new start): the stops 10 20 40 60 80, head_order 80 60 40 20 10, one score slot next to a head (a head about 24.8
  GB + a score up to 3.3 GB; 2 scores next to a head can pass 32.6 GB), the guard limit 10 USD. The 80k-only file:
  logs/jobs7_80k_only.json. Test on elisa: test_jobs7/case_e (the order, at most 1 score next to a head, 15 of 15).
- 14:22:02 UTC: the trainer ends at step 80,000 (code 0; the 80k and final pairs). 2.84 h on cf-528m, 7.83 steps/s on average,
  0 failed range reads. 14:23:52 UTC: TRAINER END; HEAD GUARD 80k (so far 3.58 USD, total 5.36 USD <= 10.0: start); HEAD START
  80k (head_lookahead.py: 4 chunks, 32 threads, pieces of 1 MB). 3.79 to 3.85 steps/s after step 1,000 (alone on the GPU,
  24,804 MiB), 0 failed range reads.
- watch7.sh: no stop of cf-528m (WATCH END at 12:22, 13:23 and 14:25 UTC).
- 14:43 UTC: head_saves7.sh (logs/head_saves7.log): each 10 min, the numbered head saves (<head>_<k>k.pth and _optimizer.pth;
  pull7.sh copies only the final pair of a head) to runner7/head_saves/, with the md5 on both sides. For a head resume after a
  stop (the rule of the orchestrator). Outside the elisa run mirror: the records and the S3 audit do not change.
- 15:31:55 UTC: HEAD END 80k (loss 0.1816 at step 15,000, 3.78 steps/s; wall time 68 min, alone on the GPU). Then SCORE START 80k
  ts (the score slot) and HEAD GUARD 60k (so far 4.67 USD, total 6.45 USD <= 10.0: start), HEAD START 60k. The 60k head next to
  a score: 3.79 to 3.88 steps/s, GPU memory 26.7 GB.
- The 80k scores (score.py of 33e5df3d, 97 configs), against run 3b (λ=1/41, results/<run 3b>/scores.csv) at 80k:

  | Context | GM-MASE | GM-CRPS | Run 3b GM-MASE | Run 3b GM-CRPS | End (UTC) |
  |---|---|---|---|---|---|
  | 32,768 (ts) | 1.4665 | 1.0147 | 1.1518 | 0.8199 | 15:42:56 |
  | 8,192 (ts_c8192) | 1.4467 | 0.9970 | 1.1413 | 0.8063 | 15:48:56 |
  | 1,024 (ts_c1024) | 1.4431 | 0.9791 | 1.2506 | 0.8522 | 15:53:56 |

  Each sent to the cf#528 orchestrator as it came (logs/scores_sent.tsv).
- 15:56 UTC: the early commit of the cf#528 orchestrator (the cf-528m losses CSV, scores.csv with the 80k rows, run.env,
  score.env, the records and the logs), while the other heads run.
- The lint of the PR (`./.vale/ste-lint.sh --changed origin/experiments`, the cf#528 orchestrator, 16:5x UTC): 7 semicolons
  (ASD-STE100 rule 8.1) in comments and docstrings of jobs7.py, rate7.py and head_lookahead.py. Fixed in the comments and
  docstrings only (the code without them is the same: ast.dump). Thus the committed copies differ from the files that ran. The
  md5 of the files that ran (logs/md5_before_lint_fix.txt): jobs7.py 1fe1dbbe572e8adf9f9c3da12ad47f28 (cf-528k and cf-528m;
  cf-528j had the version before the extra_usd change), rate7.py 4483681b5f76a400533b9de1b0732200 (tests 10 and 11;
  4f81d80031ff6cc6041c6033bfe42c1a for tests 7 to 9), head_lookahead.py 520d4254da6f257b9cc06bc2025ee9bb (the run folders of
  cf-528j, cf-528k and cf-528m; the copies in scripts/runner7/run_files/ and in results/<run>/ have the fixed docstring).
- 16:39:58 UTC: HEAD END 60k (loss 0.1899 at step 15,000; wall time 68 min, a score next to it for 22 min). HEAD GUARD 40k (so
  far 5.77 USD, total 7.49 USD <= 10.0: start), HEAD START 40k. The 60k scores: 32,768: GM-MASE 1.4931, GM-CRPS 1.0274 (run 3b
  1.2243, 0.8707), 16:49:59 UTC; 8,192: 1.4710, 1.0152 (run 3b 1.2060, 0.8509), 16:55:59 UTC; 1,024: 1.4625, 0.9851 (run 3b
  1.3011, 0.8876), 17:00:59 UTC.
- 17:49:02 UTC: HEAD END 40k (loss 0.2061; wall time 69 min). HEAD GUARD 20k (so far 6.88 USD, total 8.60 USD <= 10.0: start),
  HEAD START 20k. The 40k scores: 32,768: GM-MASE 1.5940, GM-CRPS 1.1042 (run 3b 1.4389, 0.9797), 18:00:02 UTC; 8,192: 1.5452,
  1.0684 (run 3b 1.4206, 0.9689), 18:06:02 UTC; 1,024: 1.5252, 1.0349 (run 3b 1.3997, 0.9491), 18:11:03 UTC.
- 18:56:05 UTC: HEAD END 20k (loss 0.2169; wall time 67 min). HEAD GUARD 10k (so far 7.96 USD, total 9.67 USD <= 10.0: start),
  HEAD START 10k. The 20k scores: 32,768: GM-MASE 1.6609, GM-CRPS 1.1422 (run 3b 1.6095, 1.1044), 19:07:05 UTC; 8,192: 1.5889,
  1.0969 (run 3b 1.5782, 1.0786), 19:12:05 UTC; 1,024: 1.5350, 1.0463 (run 3b 1.5470, 1.0446), 19:17:06 UTC.
- 20:09:08 UTC: HEAD END 10k (loss 0.2113; wall time 73 min; the stream gave only about 93 MB/s for some minutes near 19:55 UTC,
  0 failed range reads). The 10k scores: 20:10 UTC, jobs7.json of the box with a 3rd score slot (logs/jobs7_5heads.json is the
  file before; no head was left, thus 3 scores at once fit): 8,192: GM-MASE 1.5374, GM-CRPS 1.0518 (run 3b 1.5678, 1.0700),
  20:14:08 UTC; 1,024: 1.5238, 1.0275 (run 3b 1.5284, 1.0239), 20:16:08 UTC; 32,768: 1.6060, 1.0943 (run 3b 1.6413, 1.1202),
  20:17:09 UTC. 20:17:09 UTC: RUN END (heads 10k 20k 40k 60k 80k, scores ok 15 of 15) and QUEUE END.
- end7.sh (logs/end7.log): PULL END 0 mismatch; audit_s3.py 48 of 48 files, 0 problems (logs/audit_s3_lambda10.txt);
  fetch_box_logs7.sh 17 files, 0 mismatch; the final pair in cf-528/permanent/ (<run>_lambda10_80k_final.pth and
  _final_optimizer.pth, md5 = md5_record.tsv). 20:19:44 UTC: cf-528m destroyed (vastrun-destroy 68314678 cf-528m, rc 0;
  logs/destroy_cf-528m.log): uptime 8 h 58 min, spent 8.66 USD. Tonk: the GPU booking and the machine retracted (0 left).
  head_saves7.sh: 30 files in runner7/head_saves/ (the numbered saves of the 5 heads, md5 = box). No stop of cf-528m.
- The cost of the run: cf-528j 0.35 USD (39 min, spot), cf-528k 0.25 USD (27 min, spot), cf-528l 0.04 USD (4 min, spot), cf-528m
  8.66 USD (8 h 58 min, on demand at 0.9652 USD/h): 9.30 USD in total (the limit of the orchestrator: 10 USD). The credit:
  28.67 USD at 10:06 UTC, 14.78 USD at 20:19 UTC (logs/balance_*.txt). The difference (13.89 USD) also has the boxes of other
  sessions (llm-rl-27-vllm, then llm-rl-8-rl-generation: 5.35 USD at 20:19 UTC).
