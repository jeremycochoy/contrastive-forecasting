# Runner notes: RSphere λ=1/41 with the target of L_align detached, from scratch to 80k, on cf-528-sgtarget (run_brief_sgtarget.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run13/run_brief_sgtarget.md (2026-12-30 22:24 UTC). Orchestrator:
SendMessage to `orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, the 20k and 40k saves, each
score, the cost). Runner13 is the session `experiment: .../issues/528 [a77e29]`. PR #533 (branch
feature/contrastive-forecasting-528-stopgrad, worktree /tmp/contrastive-forecasting-528-sg), stacked on PR #532.

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| sgtarget | <run> | b4966d03 (git archive); heads c2d3a0da; scores 33e5df3d | rsphere_sgtarget.env of b4966d03 | 40 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

<run> = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sgtarget_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.
<run 3b> (RSphere λ=1/41) = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.

The run: run3b.env (RSphere λ=1/41) with `--align-stop-gradient true`, a new run from scratch, seed 1, 80k steps, D2Z 80k. The
flag detaches the target h_{t+1} of L_align (train.py, `stops_target_gradient`). The forward and the loss value do not change:
loss = 40 x l_align + the 4 SIGReg terms (POOLED_WEIGHT 4 x --align-weight 10, the default). No grad clip (grad_clip 0.0). The
trainer and the heads read the Hub stream with no token (HF_HUB_DISABLE_IMPLICIT_TOKEN=1).

## The scripts (runner12 to runner13)

The runner12 scripts are in /home/jupyter/cf_runs/cf-528/runner12/ (= scripts/runner12/ of commit b1811670). Each runner13 script
is a copy with a new name. tools/port13.py makes the copy: a new header paragraph, then "The text of runner12:" and the old
header; in the code, the names of runner12 to those of runner13. The runner then edits the values of the run by hand.
tools/bodydiff.sh shows each change of the code. The changes of the code:

- rent13.sh (label cf-528-sgtarget), setup_box13.sh, gpu_tests13.sh, head_saves13.sh, fetch_box_logs13.sh, jobs13.py: the names
  and the run only.
- offers13.py: any GPU of 31,000 MiB or more with bf16 (compute_cap 800 or more), not only the RTX 5090; the kit floor of 80
  TFLOPS to 1 TFLOPS; the rank by the total (the price x the hours: 5.97 h on an RTX 5090 from the measures of runner12; another
  GPU from the SPEED table of offers6.py of runner6, never fewer hours than the RTX 5090).
- box/measure13.sh: part 1 and the trainer path of part 2 read code_b4966d03, the head path of part 2 reads code_c2d3a0da (the
  same data.py, md5 0047cb96).
- box_prep13.sh: no init file (a new run from scratch); the GPU tests on code_b4966d03.
- make_run13.sh: the base folder is the run folder of runner12 (box_run12/<λ=1/10 run>_from80k_seed2_d2z80k/). run.env: RUN and
  FLAGS of rsphere_sgtarget.env of b4966d03, CODE /workspace/code_b4966d03, STOPS 40 80, the compile cache
  /workspace/inductor_cache/sgtarget. It checks that the FLAGS are those of run3b.env of b4966d03 with --align-stop-gradient true
  after --teacher none and the new run name, word by word.
- args_check13.py: one new ALLOWED entry, sgtarget = {align_stop_gradient, run_name}; part 1 also prints
  train.stops_target_gradient of both args; the call gives code_33e5df3d (the code of run 3b) as the code of the reference, thus
  part 2 runs.
- credit_gate13.sh: RATE_MIN 1.6 USD/h, ORDER 80 40, FIRST (save80, or trainer_end after a STOP), 1.25 h for a head with no done
  head.
- start13.sh: no init file; 3 code trees; the gate of the brief (RATE_MIN 1.6) and the cost forecast of 2 heads of 1.25 h (limit
  8.0 USD); the args check against run3b.env with part 2; the checks of the trainer of a scratch run (below).
- pull13.sh: the event SAVE ON ELISA <k>k (k = 20, 40) when both files of the save are on elisa with the md5 of the box.
- wait13.sh: SAVE ON ELISA and STOP13 in WAKE.
- end13.sh: step 5, GO (the stop 80 in jobs13.json): the final pair to permanent/<run>_sgtarget_80k_final*.pth; STOP (the stop
  40 only): the 40k pair to permanent/<run>_sgtarget_40k*.pth.
- collect13.sh: the scripts of runner13; score_table.py from runner13/tools/ (the file of b4966d03, md5 d419ec81).
- score_line13.py: the reference is results/<run 3b>/scores.csv at the same stop and context.
- New: stop13.sh (a STOP of the orchestrator: the file stop and SIGTERM to the trainer, stop_at.sh ended by its PID, a new
  jobs13.json with the stop 40 only, credit_gate13.sh ORDER=40 FIRST=trainer_end), test_jobs13/run_cases13.sh (4 cases).
- Unchanged copies of runner12: s3_put.py, audit_s3.py, box/first_look.sh, box_files/ (5 files, the same md5 as runner12).

## Before the box (elisa)

- The code folder: /home/jupyter/cf_runs/cf-528/code_b4966d03, `git archive b4966d031ad1bf978570629344d3188747bc0842` with no
  reports/, paper/, experiments/, then paper/data/gift_eval/seasonal_naive.csv (the method of setup_box6.sh; the same method gives
  61cde1ab... for c2d3a0da). 77 files, each equal to the commit. Tree md5 (the SUMS of setup_box6.sh):
  **03c2d72640915b78957f54796e056f74**. Against code_c2d3a0da, only train.py, README.md and tests/test_teacher_none.py differ:
  data.py, model.py, kernels.py, loss.py, train_head.py, score.py and timestral_blocks.py are the same files.
- tests/test_teacher_none.py of code_b4966d03 on the CPU of elisa (rnd venv, CUDA_VISIBLE_DEVICES=): 25 passed
  (logs/pytest_teacher_none_cpu_elisa.log).
- Run folder (make_run13.sh, logs/make_run13_sgtarget.log, /home/jupyter/cf_runs/cf-528/box_run13/<run>/): against the run folder
  of runner12, only RUN, FLAGS, CODE, STOPS and TORCHINDUCTOR_CACHE_DIR differ. The FLAGS against run3b.env of b4966d03: only
  --align-stop-gradient true and the run name. score.env, the 7 scripts, head_lookahead.py (256a4c1c) and train_lookahead.py
  (d70738ca): the same files.
- Args check on elisa (args_check13.py, rnd venv python, CPU; logs/args_check_sgtarget_elisa.txt): PASS. Against run3b.env of
  b4966d03, both read by b4966d03: only align_stop_gradient (false to true) and run_name differ, 81 args equal;
  train.stops_target_gradient: new True, reference False; grad_clip 0.0 (no clip). Part 2 (run3b.env with b4966d03 against
  33e5df3d): 76 keys in both codes, equal; the new flags of b4966d03: align_stop_gradient false, completep False, mup_rule None,
  residual_before_sphere false, sigreg_f_batch 0.0, sigreg_f_t 0.0, sigreg_lambda None. Part 3: 369,611 parameters.
- The step-1 reference: rows 1 to 5 of results/<run 3b>/<run 3b>_losses.csv.gz of b4966d03 (logs/run3b_rows1to5.csv). Row 1:
  loss 154.33508, l_align 1.9390242, sigreg_e 30.522316, sigreg_t 14.072208, sigreg_batch 14.226569, sigreg_residual 17.953035
  (= the brief). λ=1/10 and λ=1/100 (scratch, the Hub stream) gave the same 5 terms at step 1 (relative gap below 2e-5).
- The queue test (test_jobs13/run_cases13.sh, logs/test_jobs13_case_*.txt): case a (both credit files: the trainer alone, the
  heads of 80k then 40k one at a time, at most one score next to a head, 6 of 6 scores, QUEUE END), case b (limit 0: NO MORE
  HEADS, the files HOLD and heads_stopped, no head, no QUEUE END), case c (the 80k file only, then the 40k file 6 s after the 80k
  head: one HEAD WAIT 40k, the head starts 0.4 s after its file, 6 of 6 scores, QUEUE END), case d (a STOP 3 s after the 40k
  save: the file stop, the fake trainer ended by its PID, a new jobs13.json with the stop 40 only; TRAINER END, the 40k head
  only, 3 of 3 scores, QUEUE END).

## Box

- offers13.py (logs/offers_first.txt 22:33:16 UTC, logs/offers_before_rent.txt 22:45:27 UTC): 185 on-demand offers of the kit
  query, 2 pass the filter of the brief, both 1 x RTX 5090 (out: 86 with a download charge, 41 not 1 GPU, 52 below 31,000 MiB, 3
  in mainland China, 1 with no bf16). 66662883 (host 220936, machine 154855, California, 4,806 Mbps, reliability 0.9971):
  1.0267 + disk 0.0185 = 1.0452 USD/h, 5.97 h: **6.24 USD**. 65889319 (Maryland): 1.0852 USD/h, 6.48 USD.
- vastrun-provision has no disk option (vastrun-kit#45 is open): rent13.sh uses vastrun-forward, as runner12.
- cf-528-sgtarget = vast 69057740 (rent13.sh, logs/rent_cf-528-sgtarget.log): on demand (is_bid False, dph_total 1.04519),
  1 x RTX 5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs), 63 GB RAM, disk 100 GB, driver 580.178.04, CUDA 13.0
  (logs/status_cf-528-sgtarget.txt). Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40003 root@131.226.222.25.
  Rented 22:45:51 UTC (the create call), ssh at 22:47:53 UTC. box.env: PRICE 1.0452, RENT 2026-12-30T22:45:51Z, EXTRA_USD 0.
- Tonk (logs/tonk_*_cf-528-sgtarget*.txt, tonk.env): machine cf-528-sgtarget
  did:key:z6Mk5KbHHV3jPLkLH6vEXMQczv6Vy4bzdYLSQsNbnKEMWBCf, gpu-booking GPU 0 did:key:z6MkJ8onnakxeeTc3tb73QyX3b5e6vePQPFdBSGBEsKu46Ki.
- The credit: 13.79 USD at 22:45 UTC (before the rent). The other running box of the account: llm-rl-8-rl-generation, 0.4718 USD/h.

## Before the trainer (cf-528-sgtarget)

- setup_box13.sh (logs/setup_box13.log, 22:48 to 22:50 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches),
  setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_b4966d03
  03c2d726... (the trainer), /workspace/code_c2d3a0da 61cde1ab... (the heads), /workspace/code_33e5df3d 4045c5bf... (the scores):
  MATCH.
- box_prep13.sh (logs/box_prep13.log, 22:50 to 22:51 UTC): the first look (logs/box_first_look_cf-528-sgtarget.txt: disk write
  654 MB/s, read 411 MB/s, random 64 KB 159 MB/s); the 8 test files in /workspace/runner13 (the same md5 on both sides);
  measure13.sh and gpu_tests13.sh started at 22:50:44 UTC.
- The stream test (box/measure13.sh, CPU only, no token): 1. stream_hash.py, 300 batches: **the 30 hashes = hash_box.txt of
  cf-528j**, 10.49 batches/s after batch 10. 2. The stream path of the run folder: la_stream_hash.py 30 of 30 trainer batches =
  hash_box.txt of cf-528j, head_check7.py 20 of 20 head batches = head_hash_default.txt of cf-528j.
- GPU tests of code_b4966d03 (gpu_tests13.sh, GPU 0, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed,
  test_lambda 14 passed (rc 0 each).
- The cost before the trainer (start13.sh, 22:55:18 UTC): so far 0.16 USD (0.16 h at 1.0452 USD/h), the rest 5.79 h (trainer
  2.89 h, 2 heads x 1.25 h, the last scores 0.25 h, the end 0.15 h): **6.21 USD at the end** (limit 8.0). The credit gate of the
  trainer (the brief): credit 13.58 - (2.89 + 0.25 + 0.15) h x 1.6 USD/h (the larger of 1.6 and this box 1.0452 + the other box
  0.4718) = 8.32 USD >= 3.0: START (logs/balance_before_trainer.txt).
- The run folder on the box: md5 of the tree 835238218e033b77a91b7d702a684681 on both sides.
- Args check on the box (logs/args_check_sgtarget_box.txt): PASS, the same lines as on elisa.

## Run

- 22:55:59 UTC: QUEUE START (jobs13.py PID 7869). 22:56:54 UTC: TRAINER START (supervise.sh 7945, trainer PID 7990, through
  train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_DEVICES=0,
  HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/sgtarget. "Hub token: no" (run.sh).
- The first CSV rows (logs/start_checks_sgtarget.txt): the command has --teacher none --align-stop-gradient true and --seed 1, no
  --init-from, --align-weight, --lambda, --resume or --data-root; no line "starts at step 0 from the weights of". The line of the
  parameters and the line of the first batch = those of run 3b (369,611 parameters; 41 target rows, 12 past covariate rows, 0
  padding rows). The header of the losses CSV = that of run 3b. Rows 1 to 5: loss = 40 x l_align + the 4 SIGReg terms (largest
  relative gap 8.71e-08).
- **Step 1 against row 1 of run 3b** (the brief: each within 0.5 %): loss 154.334427 (154.335083, gap 0.0004 %), l_align 1.939011
  (1.939024, 0.0007 %), sigreg_e 30.522316 (30.522316, 0.0000 %), sigreg_t 14.072216 (14.072208, 0.0001 %), sigreg_batch
  14.226579 (14.226569, 0.0001 %), sigreg_residual 17.952860 (17.953035, 0.0010 %). The largest gap 0.0010 %. hf_rows_consumed 53,
  synth_rows_consumed 6, mixup_applied 1: equal. The 5 terms equal those of step 1 of λ=1/10 and λ=1/100 (the same Hub stream).
- Rows 2 to 5 against run 3b (logs/start_rows_against_run3b.txt): relative gaps 5e-7 to 1.6e-4, larger at each step (the
  learning rate of step 1 is 1e-7: the first updates are small).
- 7.7 to 8.5 steps/s at the start. The puller (pull13.sh, from 22:58:03 UTC): the 0k pair at 23:00 UTC and the 1k pair at 23:03
  UTC on elisa and in S3 (md5 = box; ls on elisa: 1,527,213 and 3,070,201 bytes).
- From 22:58:39 UTC on elisa: credit_gate13.sh (it waits for the 80k save of the trainer) and end13.sh (it waits for QUEUE END).
- The orchestrator got the box and its price (22:49 UTC), and the trainer start (22:59 UTC).
- Tonk: the machine and the GPU booking to "running" (the trainer PID 7990).
- The means of the losses CSV against run 3b, the same steps (information only): steps 1,001 to 2,000: l_align 1.3094 (run 3b
  0.3936), sigreg_e 7.08 (7.19), sigreg_t 3.60 (8.61), sigreg_batch 6.90 (9.77), sigreg_residual 9.85 (10.15).
- 23:40:49 UTC: SAVE ON ELISA 20k (<run>_20k.pth 1,527,285 bytes, md5 8727258e; the optimizer file 3,070,392 bytes, md5 650a860d; md5 = box by md5sum on both sides). The line to the orchestrator at 23:42 UTC. The trainer at step 21,400 (7.97 steps/s).
- 00:22:46 UTC: SAVE ON ELISA 40k (<run>_40k.pth 1,527,285 bytes, md5 cbdf5c0b; the optimizer file 3,070,392 bytes, md5 d2130ed0; md5 = box by md5sum on both sides; both in S3). The line to the orchestrator at 00:24 UTC (the trainer at step 41,400, 7.84 steps/s). The mean of steps 39,001 to 40,000 (run 3b): l_align 0.9717 (0.2634), sigreg_e 4.315 (2.763), sigreg_t 2.384 (4.576), sigreg_batch 6.511 (9.835), sigreg_residual 8.458 (11.730), loss 60.54 (39.44). The credit: 11.38 USD at 00:23 UTC.
- 00:29 UTC: **STOP** of the orchestrator ("The content of f at the 40k save is -0.040 (folds -0.04, -0.02, -0.12, 0.04), thus
  0.15 or less. Stop the trainer now with stop13.sh: its 40k save is the last save that counts. Then the 40k head only, its 3
  scores, and the end"). The 30-min timer of the resend rule: stopped (the answer came 6 min after the line).
- stop13.sh (logs/stop13.log, 00:30:23 to 00:31:06 UTC): the 40k pair on the box and on elisa (md5_record.tsv); the file stop,
  then SIGTERM to the trainer 7990 at 00:30:37 UTC (the last CSV row before the signal: step 44,800). The trainer ended with
  code 143 (supervise.sh: "stop file, end"); the last CSV row: step 44,860; no save after 40k (the 45k save did not come).
  stop_at.sh 7946 ended by its PID; oom_guard.sh ended at the file stop. The new jobs13.json of the box: the stop 40 only,
  head_order [40] (the old file: /workspace/runner13/logs/jobs13_go.json). credit_gate13.sh 2316824 ended by its PID; the new one
  (ORDER=40 FIRST=trainer_end): pid 371765.
- 00:30:56 UTC: TRAINER END (jobs13.py): 1.57 h (22:56:54 to 00:30:37 UTC), 44,860 steps.
- 00:31:14 UTC: CREDIT GATE 40k (at the end of the trainer): credit 11.19 USD; time 1.65 h (the rest 0 h, this head 1.25 h, its
  3 scores 0.25 h, the end 0.15 h); rate 1.6 USD/h (the larger of 1.6 and this box 1.0452 + the other box 0.4718);
  11.19 - 1.65 x 1.6 = 8.55 USD >= 3.0: START.
- 00:31:56 UTC: HEAD GUARD 40k (so far 1.85 USD, 1 head left x 1.25 h, total at the end 3.57 USD <= 8.0: start), **HEAD START
  40k** (follow_heads.sh 22880, train_head.py 22925, 22.6 GB on GPU 0). head_saves13.sh from 00:33:05 UTC. Tonk: the GPU booking
  with the PIDs of the head (logs/tonk_gpu_cf-528-sgtarget_0_heads.txt). The line to the orchestrator at 00:34 UTC.
- The head rate: 2.88 steps/s at step 500, 3.58 steps/s at step 1,000 (ETA 1.1 h), 0 failed range reads, train_head.py at 187 %
  CPU.
- The branch: commit 825d7bbb (2026-12-30 22:26:57 UTC, implementation review 8236567480) on top of b4966d03 changes only
  tests/test_teacher_none.py. The code of the run stays b4966d03 (the brief). The test file of 825d7bbb with the code of
  b4966d03, on the CPU of elisa: 26 passed (logs/pytest_teacher_none_825d7bbb_cpu_elisa.log).
- 01:40:58 UTC: **HEAD END 40k** (loss 0.1864 at step 15,000; 1.15 h; 3.6 to 3.7 steps/s; 0 failed range reads). The final pair
  of the head on elisa and in S3 at 01:41 UTC (pull13.sh). The 6 numbered saves of the head (5k, 10k, 15k and their optimizer
  files) on elisa in runner13/head_saves/, the same md5 as the box (the pass of 01:44:17 UTC). head_saves13.sh stopped by its PID
  after the destroy.
- The 3 scores of 40k (score code 33e5df3d, GM-MASE / GM-CRPS, 97 configs), 2 at once on GPU 0 (slots 0 and 1), sent to the
  orchestrator as they came (logs/scores_sent.tsv):

  | Context | sgtarget at 40k | RSphere λ=1/41 at 40k |
  |---|---|---|
  | 32,768 (ts) | 1.5789 / 1.0927 | 1.4389 / 0.9797 |
  | 8,192 (ts_c8192) | 1.5302 / 1.0574 | 1.4206 / 0.9689 |
  | 1,024 (ts_c1024) | 1.4760 / 0.9950 | 1.3997 / 0.9491 |

- 01:50:59 UTC: RUN END (heads done 40k; scores ok 3 of 3) and QUEUE END.
- The losses CSV (the elisa mirror): 44,860 rows, steps 1 to 44,860 with no gap, 0 NaN or inf; loss = 40 x l_align + the 4 SIGReg
  terms on each row (largest relative gap 1.58e-07). Step 44,860: l_align 1.1646, sigreg_e 3.568, sigreg_t 1.823, sigreg_batch
  3.507, sigreg_residual 3.297, loss 58.780.
- The saves of the trainer on elisa and in S3: 0k, 1k, 5k, 10k, ..., 40k (18 files, md5 = box). No save after 40k.

## The end

- end13.sh (logs/end13.log): END CHECK 1 at 01:51:37 UTC (QUEUE END, the 40k head, 3 of 3 scores ok; the stop 40 only in the
  jobs13.json of the box). PULL END at 01:52:28 UTC: 76 files on elisa, 0 mismatch (md5_check.txt); 22 .pth files on elisa and 22
  in S3 (9 trainer pairs: 0k, 1k, 5k, 10k, ..., 40k; the final pair of the head). audit_s3.py: 22 files of md5_record.tsv, 0
  problems (logs/audit_s3_sgtarget.txt). fetch_box_logs13.sh: 15 files, 0 mismatch. STOP: the 40k pair of the trainer to
  cf-528/permanent/<run>_sgtarget_40k.pth and _40k_optimizer.pth (md5 cbdf5c0b and d2130ed0 = md5_record.tsv).
- 01:53:33 UTC: **BOX DESTROYED** (vastrun-destroy 69057740 cf-528-sgtarget, rc 0; logs/destroy_cf-528-sgtarget.log): uptime 3 h
  7 min, spent 3.26 USD. vastrun-status: no row 69057740. Tonk: the GPU booking and the machine retracted (0 entries of
  cf-528-sgtarget left).
- **The cost: 3.26 USD** (3 h 7 min at 1.0452 USD/h, no stop of the box, no resume; the limit was 8.0 USD). The credit: 13.79 USD
  at 22:45 UTC (before the rent), 9.10 USD at 01:53 UTC (after the destroy; logs/balance_after.txt). The drop also has the other
  box of the account (llm-rl-8-rl-generation, 0.4718 USD/h).
- Not used: resume13.sh and start13r.sh (the box did not stop). They stay in runner13/ on elisa, not in the commit (as the resume
  scripts of runner12). Before a resume on a new box, move the logs of the old box (setup_box13.log, setup_base_box.log,
  box_prep13.log, gpu_tests/, measure13.log, box.env) to logs/<old label>/: start13r.sh reads setup_box13.log.
