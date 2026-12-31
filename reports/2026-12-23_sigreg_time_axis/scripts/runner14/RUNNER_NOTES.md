# Runner notes: RSphere λ=1/100 with the target of L_align detached, from scratch, on cf-528-sgt-l100 (run_brief_sgtarget_lambda100.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run14/run_brief_sgtarget_lambda100.md (2026-12-31 08:1x UTC). Orchestrator:
SendMessage to `orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, the 10k, 20k and 40k saves, each
score, the cost). Runner14 is the session `experiment: .../issues/528 [737703]`. PR #533 (branch
feature/contrastive-forecasting-528-stopgrad, worktree /tmp/contrastive-forecasting-528-sg).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| sgtarget_lambda100 | <run> | b4966d03 (git archive); heads c2d3a0da; scores 33e5df3d | rsphere_sgtarget_lambda100.env of 1393a4ff | 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

<run> = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sgtarget_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.
<λ=1/100 run> (RSphere λ=1/100) = timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k.

The run: rsphere_lambda100.env (RSphere λ=1/100) with `--align-stop-gradient true`, a new run from scratch, seed 1, 80k steps, D2Z
80k. The flag detaches the target h_{t+1} of L_align (train.py, `stops_target_gradient`). The forward and the loss value do not
change: loss = 0.99 x l_align + 0.01 x the 4 SIGReg terms (train.py pooled_terms: L_align at 1 - λ, each SIGReg term at λ). No grad
clip (grad_clip 0.0). The trainer and the head read the Hub stream with no token (HF_HUB_DISABLE_IMPLICIT_TOKEN=1).

## The scripts (runner13 to runner14)

The runner13 scripts are in /home/jupyter/cf_runs/cf-528/runner13/ (= scripts/runner13/ of the branch head). Each runner14 script is
a copy with a new name: tools/port14.py (port13.py with STOP13 in NAMES) makes the copy, tools/sub14.py (new) makes the edits of the
values with a count check, tools/bodydiff14.sh shows each change of the code. The changes of the code:

- rent14.sh (label cf-528-sgt-l100), setup_box14.sh, gpu_tests14.sh, box/measure14.sh, box_prep14.sh, head_saves14.sh,
  fetch_box_logs14.sh, wait14.sh (STOP14 in WAKE), jobs14.py, resume14.sh: the names and the run only.
- offers14.py: the hours of this run, 0.2 + 2.87 + 1 head x 1.25 + 0.25 + 0.15 = 4.72 h on an RTX 5090.
- make_run14.sh: the base folder is the run folder of runner13 (box_run13/<run of runner13>/: CODE code_b4966d03). run.env: RUN and
  FLAGS of rsphere_sgtarget_lambda100.env of 1393a4ff, STOPS 80, the compile cache /workspace/inductor_cache/sgtarget_lambda100. It
  checks that the FLAGS are those of rsphere_lambda100.env of 1393a4ff with --align-stop-gradient true after --teacher none and the
  new run name, word by word, with --lambda 0.01 and no --align-weight.
- args_check14.py: one new ALLOWED entry, sgtarget_lambda100 = {align_stop_gradient, run_name}; part 1 checks
  stops_target_gradient (True, False) and teacher none, align_stop_gradient true, sigreg_lambda 0.01, seed 1; the call gives
  code_c2d3a0da (the code of the λ=1/100 run) as the code of the reference, thus part 2 runs.
- credit_gate14.sh: RATE_MIN 1.4 USD/h, ORDER 80 (the head of 80k only).
- start14.sh: the gate of the brief before the trainer, credit - (1.44 h + 0.15 h) x rate >= 3.0 USD (RATE_MIN 1.4); the cost
  forecast of 1 head of 1.25 h with the limit 5.5 USD; the args check against rsphere_lambda100.env with part 2 against
  code_c2d3a0da; the checks of the trainer with --lambda 0.01 in the command, loss = 0.99 x l_align + 0.01 x the 4 SIGReg terms,
  and step 1 against row 1 of the λ=1/100 run (logs/lambda100_rows1to5.csv).
- pull14.sh: the event SAVE ON ELISA <k>k for k = 10, 20 and 40.
- end14.sh: step 1 accepts no head after a STOP (no stop in the jobs14.json of the box); step 5, GO: the final pair (or the 80k
  pair) to permanent/<run>_80k_final*.pth; STOP: the newest whole save pair to permanent/<run>_<k>k*.pth.
- stop14.sh (new, from stop13.sh): the file stop and SIGTERM to the trainer, stop_at.sh ended by its PID, a new jobs14.json with no
  stop (no head, no score), credit_gate14.sh ended by its PID. Then jobs14.py ends the queue and end14.sh does the end.
- score_line14.py: the reference is results/<λ=1/100 run>/scores.csv at the same stop and context.
- start14r.sh (for a stop of the box or a RESUME after a PAUSE): start13r.sh with the changes of start14.sh; the gate of the resume
  is credit - (the trainer to its next check, 40k, or to 80k + 0.15 h) x rate >= 3.0 USD.
- test_jobs14/: make_fake14.sh and run_cases14.sh (the stop 80 only; case d is a STOP after the 10k save).
- Unchanged copies of runner13: s3_put.py, audit_s3.py, box/first_look.sh, box_files/ (5 files, the same md5 as runner13),
  tools/score_table.py (d419ec81).

## Before the box (elisa)

- The code trees on elisa (the SUMS of setup_box6.sh): code_b4966d03 **03c2d72640915b78957f54796e056f74** (the trainer),
  code_c2d3a0da 61cde1ab98b3b9901da7965522ccbd0e (the heads, part 2 of the args check), code_33e5df3d
  4045c5bf525f603d15093bdd087b6c3a (the scores): the md5 of runner13.
- rsphere_lambda100.env is the same file at b4966d03 and at 1393a4ff (git diff: no change). Its FLAGS = the FLAGS of
  results/<λ=1/100 run>/run.env.
- Run folder (make_run14.sh, logs/make_run14_sgtarget_lambda100.log, /home/jupyter/cf_runs/cf-528/box_run14/<run>/): against the
  run folder of runner13, only RUN, FLAGS, STOPS (80) and TORCHINDUCTOR_CACHE_DIR differ. The FLAGS against rsphere_lambda100.env of
  1393a4ff: only --align-stop-gradient true and the run name. score.env, the 7 scripts, head_lookahead.py (256a4c1c) and
  train_lookahead.py (d70738ca): the same files.
- Args check on elisa (args_check14.py, rnd venv python, CPU; logs/args_check_sgtarget_lambda100_elisa.txt): PASS. Against
  rsphere_lambda100.env, both read by b4966d03: only align_stop_gradient (false to true) and run_name differ, 81 args equal;
  train.stops_target_gradient: new True, reference False; the new args: teacher none, align_stop_gradient true, sigreg_lambda
  0.01, seed 1; grad_clip 0.0 (no clip). Part 2 (rsphere_lambda100.env with b4966d03 against c2d3a0da): 82 keys in both codes,
  equal; the new flag of b4966d03: align_stop_gradient false. Part 3: 369,611 parameters.
- The step-1 reference: rows 1 to 5 of results/<λ=1/100 run>/<λ=1/100 run>_losses.csv.gz of 1393a4ff (logs/lambda100_rows1to5.csv,
  md5 9f016cdc). Row 1: loss 2.6873603, l_align 1.9390109, sigreg_e 30.522316, sigreg_t 14.072216, sigreg_batch 14.226579,
  sigreg_residual 17.952833 (= the brief); 0.99 x l_align + 0.01 x the 4 terms = 2.6873602.
- The queue test (test_jobs14/run_cases14.sh, logs/test_jobs14_case_*.txt): case a (the credit file at the start: the trainer
  alone, the 80k head, 3 of 3 scores, QUEUE END), case b (limit 0: NO MORE HEADS, the files HOLD and heads_stopped, no head, no QUEUE
  END), case c (the 80k file 6 s after the end of the trainer: one HEAD WAIT 80k, the head starts 0.9 s after its file, 3 of 3
  scores, QUEUE END), case d (a STOP 3 s after the 10k save: the file stop, the fake trainer ended by its PID, a new jobs14.json with
  no stop; TRAINER END, no head, no score, RUN END, QUEUE END).

## Box

- offers14.py (logs/offers_first.txt 08:18:44 UTC, logs/offers_before_rent.txt 08:19:00 UTC): 219 on-demand offers of the kit
  query, 1 passes the filter of the brief: 65889319 (1 x RTX 5090, host 220936, machine 110781, Maryland, 5,603 Mbps, reliability
  0.9952): 0.9067 + disk 0.0185 = 0.9252 USD/h, 4.72 h: **4.37 USD**. Offer 60188315 of the brief (0.912 USD/h at 07:56 UTC) was not
  in the search.
- cf-528-sgt-l100 = vast 69141771 (rent14.sh, logs/rent_cf-528-sgt-l100.log): on demand (is_bid False, dph_total 0.92519), 1 x RTX
  5090 (32,607 MiB), AMD EPYC 9115 (12 CPUs), 64 GB RAM, disk 100 GB, driver 580.178.04, CUDA 13.0 (logs/status_cf-528-sgt-l100.txt).
  Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime. ssh -p 40080 root@131.226.219.19. Rented 08:19:07 UTC (the create call), ssh
  at 08:20:40 UTC. box.env: PRICE 0.9252, RENT 2026-12-31T08:19:07Z, EXTRA_USD 0.
- Tonk (logs/tonk_*_cf-528-sgt-l100*.txt, tonk.env): machine cf-528-sgt-l100
  did:key:z6Mk6oS1BhNAeeUpoWbmRNdK1FejHuGS5kDfT832tSimqNNm, gpu-booking GPU 0 did:key:z6Mk4AdbU4jiE2pjMjScAMddFhjmgPq2o44T2RHFTEBk7S98.
- The credit: 106.04 USD at 08:19 UTC (before the rent; the brief: 6.23 USD at 07:54 UTC). The other running box of the account:
  llm-rl-8-rl-generation, 0.4718 USD/h.
- The orchestrator got the box and its price at 08:2x UTC.

## Before the trainer (cf-528-sgt-l100)

- setup_box14.sh (logs/setup_box14.log, 08:20 to 08:23 UTC): gcc, seed_gift_eval.sh (175 files, 1,522 MB, 0 size mismatches),
  setup_base_box.sh: GIFT-Eval data md5 match, imports rc 0. Code trees, md5 on elisa and on the box: /workspace/code_b4966d03
  03c2d726... (the trainer), /workspace/code_c2d3a0da 61cde1ab... (the heads), /workspace/code_33e5df3d 4045c5bf... (the scores):
  MATCH.
- box_prep14.sh (logs/box_prep14.log, 08:23 to 08:24 UTC): the first look (logs/box_first_look_cf-528-sgt-l100.txt: disk write
  1.0 GB/s, read 441 MB/s, random 64 KB 139 MB/s); the 8 test files in /workspace/runner14 (the same md5 on both sides);
  measure14.sh and gpu_tests14.sh started at 08:24:14 UTC.
- The stream test (box/measure14.sh, CPU only, no token): 1. stream_hash.py, 300 batches: **the 30 hashes = hash_box.txt of
  cf-528j**, 9.03 batches/s after batch 10. 2. The stream path of the run folder: 30 of 30 trainer batches = hash_box.txt of
  cf-528j, 20 of 20 head batches = head_hash_default.txt of cf-528j.
- GPU tests of code_b4966d03 (gpu_tests14.sh, GPU 0, logs/gpu_tests/): test_kernels 146 passed, test_sigreg_residual 15 passed,
  test_lambda 14 passed (rc 0 each).
- The cost before the trainer (start14.sh, 08:29:49 UTC): so far 0.17 USD (0.18 h at 0.9252 USD/h), the rest 4.54 h (trainer 2.89 h,
  1 head x 1.25 h, the last scores 0.25 h, the end 0.15 h): **4.36 USD at the end** (limit 5.5). The credit gate of the trainer (the
  brief): credit 105.81 - (1.44 h + 0.15 h) x 1.4 USD/h (the larger of 1.4 and this box 0.9252 + the other box 0.4718) = 103.58 USD
  >= 3.0: START (logs/balance_before_trainer.txt).
- The run folder on the box: md5 of the tree f72e5db75a4b69a59b982f8a7e944c99 on both sides.
- Args check on the box (logs/args_check_sgtarget_lambda100_box.txt): PASS, the same lines as on elisa.

## Run

- 08:30:31 UTC: QUEUE START (jobs14.py PID 7732). 08:31:26 UTC: TRAINER START (supervise.sh 7808, trainer PID 7855, through
  train_lookahead.py: "4 chunks in flight for each large family, 32 read threads"). The environment: CUDA_VISIBLE_DEVICES=0,
  HEAD_LOOKAHEAD=4, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, no HF_HUB_OFFLINE, no token, 4 threads, expandable_segments,
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/sgtarget_lambda100. "Hub token: no" (run.sh).
- The first CSV rows (logs/start_checks_sgtarget_lambda100.txt): the command has --teacher none --align-stop-gradient true
  --lambda 0.01 and --seed 1, no --init-from, --align-weight, --resume or --data-root; no line "starts at step 0 from the weights
  of". The line of the parameters and the line of the first batch = those of λ=1/100 (369,611 parameters; 41 target rows, 12 past
  covariate rows, 0 padding rows). The header of the losses CSV = that of λ=1/100. Rows 1 to 5: loss = 0.99 x l_align + 0.01 x the 4
  SIGReg terms (largest relative gap 6.74e-08).
- **Step 1 against row 1 of λ=1/100** (the brief: each within 0.5 %): loss 2.687361 (2.687360, gap 0.0000 %), l_align 1.939012
  (1.939011, 0.0001 %), sigreg_e 30.522316 (30.522316, 0.0000 %), sigreg_t 14.072216 (14.072216, 0.0000 %), sigreg_batch 14.226579
  (14.226579, 0.0000 %), sigreg_residual 17.952858 (17.952833, 0.0001 %). The largest gap 0.0001 %. hf_rows_consumed 53,
  synth_rows_consumed 6, mixup_applied 1: equal.
- Rows 2 to 5 against λ=1/100 (logs/start_rows_against_lambda100.txt): relative gaps 4e-7 to 2.8e-4, larger at each step (the
  learning rate of step 1 is 1e-7: the first updates are small).
- 6.7 to 7.6 steps/s at step 800 (GPU use 58 %). The puller (pull14.sh) from 08:32:32 UTC.
- From 08:32:51 UTC on elisa: credit_gate14.sh (it waits for the 80k save of the trainer) and end14.sh (it waits for QUEUE END).
- The orchestrator got the box and its price (08:2x UTC), and the trainer start (08:34 UTC).
- Tonk: the machine and the GPU booking to "running" (the trainer PID 7855).
- The losses CSV, steps 1 to 1,000 and 9,001 to 10,000 against λ=1/100 (tools/means14.py, information only): steps 9,001 to 10,000:
  loss 1.0551 (λ=1/100 0.5830), l_align 0.7992 (0.2058), sigreg_e 5.1124 (3.6259), sigreg_t 4.0075 (5.8983), sigreg_batch 7.6133
  (9.7359), sigreg_residual 9.6581 (18.6711).
- 08:57:18 UTC: SAVE ON ELISA 10k (<run>_10k.pth 1,528,205 bytes, md5 a4eb36c6; the optimizer file 3,072,493 bytes, md5 c38ed348;
  md5 = box by md5sum on both sides; both in S3). The line to the orchestrator at 08:58 UTC (the trainer at step 11,200, 7.67
  steps/s).
- 09:07 UTC: **GO** of the orchestrator after the 10k check ("The content of h is 0.696 (the stop limit is below 0.50). The content
  of f is 0.184 and the swap is 0.054. The trainer goes on"). The answer came 9 min after the line.
- 09:19:08 UTC: SAVE ON ELISA 20k (<run>_20k.pth 1,528,205 bytes, md5 94270fd7; the optimizer file 3,072,493 bytes, md5 f0cf5e79;
  md5 = box by md5sum on both sides; both in S3). The line to the orchestrator at 09:20 UTC (the trainer at step 21,800, 6.89
  steps/s). Steps 19,001 to 20,000 against λ=1/100: loss 1.1126 (0.5755), l_align 0.8645 (0.1811), sigreg_e 5.6934 (3.3661),
  sigreg_t 3.1884 (7.2532), sigreg_batch 7.3363 (12.1528), sigreg_residual 9.4614 (16.8460).
- 09:30 UTC: **STOP** of the orchestrator after the 20k check ("STOP sgtarget_lambda100 after the 20k check. The content of f is
  0.089, below the limit of 0.15 (the rule of the brief). Stop the trainer at once, then do the end: no head, no score ... For the
  record: content of h 0.607, forecast_r2 0.323, swap 0.092 at 20k"). The answer came 10 min after the line.
- stop14.sh (logs/stop14.log, 09:30:26 to 09:31:05 UTC): the newest pair on the box was 25k (on elisa, md5_record.tsv); the file
  stop, then SIGTERM to the trainer 7855 at 09:30:37 UTC (the last CSV row before the signal: step 26,600). The trainer ended with
  code 143 (supervise.sh: "stop file, end"); the last CSV row: step 26,600; no save after 25k. stop_at.sh 7809 ended by its PID;
  oom_guard.sh ended at the file stop. The new jobs14.json of the box: no stop, head_order [] (the old file:
  /workspace/runner14/logs/jobs14_go.json). credit_gate14.sh 20642 ended by its PID.
- 09:31:27 UTC: TRAINER END (jobs14.py): 0.99 h (08:31:26 to 09:30:37 UTC), 26,600 steps. RUN END (heads done none; scores ok 0
  of 0) and QUEUE END.
- The losses CSV (the elisa mirror): 26,600 rows, steps 1 to 26,600 with no gap, 0 NaN or inf; loss = 0.99 x l_align + 0.01 x the
  4 SIGReg terms on each row (largest relative gap 1.88e-07). Step 26,600: loss 1.3898, l_align 1.0956, sigreg_e 6.3161, sigreg_t
  3.5651, sigreg_batch 9.0041, sigreg_residual 11.629.
- The saves of the trainer on elisa and in S3: 0k, 1k, 5k, 10k, 15k, 20k, 25k (14 files, md5 = box). No save after 25k. No head and
  no score (the STOP).

## The end

- end14.sh (logs/end14.log): END CHECK 1 at 09:31:40 UTC (QUEUE END; no head, 0 of 0 scores; no stop in the jobs14.json of the
  box). PULL END at 09:32:32 UTC: 37 files on elisa, 0 mismatch (md5_check.txt); 14 .pth files on elisa and 14 in S3 (7 trainer
  pairs: 0k, 1k, 5k, 10k, 15k, 20k, 25k). audit_s3.py: 14 files of md5_record.tsv, 0 problems (logs/audit_s3_sgtarget_lambda100.txt).
  fetch_box_logs14.sh: 13 files, 0 mismatch. STOP: the newest whole pair (25k) to cf-528/permanent/<run>_25k.pth and
  _25k_optimizer.pth (md5 8a4e151f and 3ffc6e29 = md5_record.tsv).
- 09:33:32 UTC: **BOX DESTROYED** (vastrun-destroy 69141771 cf-528-sgt-l100, rc 0; logs/destroy_cf-528-sgt-l100.log): uptime 1 h
  14 min, spent 1.14 USD. vastrun-status: no row 69141771. Tonk: the GPU booking and the machine retracted (0 entries of
  cf-528-sgt-l100 left).
- **The cost: 1.14 USD** (1 h 14 min at 0.9252 USD/h, no stop of the box, no resume; the brief: a STOP at 20k costs about 1.2 USD;
  the limit was 5.5 USD). The credit: 106.04 USD at 08:19 UTC (before the rent), 104.33 USD at 09:33 UTC (after the destroy;
  logs/balance_after.txt). The drop also has the other box of the account (llm-rl-8-rl-generation, 0.4718 USD/h).
- Not used: resume14.sh and start14r.sh (the box did not stop, no PAUSE), head_saves14.sh and score_line14.py (no head, no score).
  They stay in runner14/ on elisa, not in the commit (as the resume scripts of runner13).

## Resume from 25k to 80k (run_brief_sgtarget_lambda100_resume.md)

The 20k and 40k rules are withdrawn (PR #533, comment 8250648822). Session `experiment: .../issues/528 [9d7e2f]` resumed the run from
its 25k save to 80k, then made the 80k head and its 3 scores. The trainer wrote `<run>_r2_*`. logs/cf-528-sgt-l100/ keeps the files
of the first box.

- Changes (each script gives them in its first lines): resume14.sh (AFTER_STOP=1: the files of the STOP in the elisa mirror to
  logs/resume_<UTC>/), start14r.sh (LIMIT 6.0 USD, 7.49 steps/s, the gate of the brief, the D2Z check, the first row against the
  first CSV), pull14.sh (SAVE ON ELISA 40k, 60k, 80k, also _r<n>_), end14.sh (a new PULL END, logs/box_<label>/, the _r<n>_final
  pair), jobs14.json, offers14.py (3.94 h), score_line14.py (λ=1/41, [S64]), collect14.sh; new: tools/offers_poll14.sh.
- Box: cf-528-sgt-l100r = vast 69156813 (offer 66662876, 1 x RTX 5090, host 220936, machine 154853, California, 4,566 Mbps,
  reliability 0.9971; 0 offers passed at 09:58 UTC, 2 at 10:00 UTC): 0.9385 USD/h, 3.94 h: 3.70 USD. Rent 10:00:57 UTC. Credit 104.08.
- Before the trainer: 3 code trees MATCH; GPU tests 146, 15, 14 passed; the stream test 30 of 30 hashes, 8.45 batches/s; the tree
  md5 e8a454f0 on both sides; args check PASS. Gate: 103.88 - 2.49 h x 1.4103 = 100.37 USD >= 3.0.
- **The resume: step 25,000** (10:11:38 UTC): "resumed <run>_25k.pth at step 25000", the _r2 CSV from step 25,001. D2Z: the save
  record (linear, 80,000, 1e-3, 10,000) = the FLAGS, rate 7.857e-4 at step 25,001. Row 25,001: loss 0.7960, l_align 0.5814 (the
  first CSV: 0.8897, 0.6907 at the same row counts: new windows). 2 false alarms at the start: STALL (the old CSV) and TRAINER
  RESTART (the start line of the first box in supervise.log).
- The trainer: 10:11:38 to 12:06:21 UTC (8.0 steps/s), code 0, 0 NaN or inf. On elisa and in S3, md5 = box: r2_40k 10:45:52
  (37cb6158), r2_60k 11:25:31 (4d6a30d4), r2_80k 12:07:15 UTC (d012d449), and r2_final.
- The 80k head: gate 101.15 - 1.67 h x 1.4103 = 98.79 USD; 12:07:40 to 13:14:42 UTC. GM-MASE / GM-CRPS: 32,768 1.2540 / 0.8839;
  8,192 1.2367 / 0.8749; 1,024 1.3275 / 0.9090. Cost of the resume up to 13:24:49 UTC: 3.40 h x 0.9385 = 3.19 USD.

## Extra heads (the cf#528 orchestrator, 13:2x UTC)

- No destroy after the 80k scores: the file HOLD on the box, end14.sh ended by its PID. This box: the heads of 10k, 20k (the
  first part), r2_40k and r2_60k, one at a time (jobs14.json: stops 80 10 20 40 60, guard from 13:24:49 UTC, limit 6.5 USD;
  credit_gate14.sh ORDER="10 20 40 60" FIRST=trainer_end). tools/release_hold14.sh removes HOLD at the second RUN END.
- GM-MASE / GM-CRPS at 32,768; 8,192; 1,024: 10k 1.3467 / 0.9411; 1.3279 / 0.9295; 1.3726 / 0.9413. 20k 1.3939 / 0.9686; 1.3835 /
  0.9590; 1.4265 / 0.9783. r2_40k 1.2927 / 0.8854; 1.2668 / 0.8717; 1.3463 / 0.9125. r2_60k 1.2157 / 0.8523; 1.2093 / 0.8410; 1.3438 / 0.9193.
- end14.sh 18:51 to 18:54 UTC: 228 files, 0 mismatch; 48 .pth in S3; permanent/<run>_80k_final*.pth. DESTROYED 18:54:13 UTC: 8 h 52
  min, 8.34 USD (resume 3.19, heads 5.15). Credit 83.86 USD. Boxes B and C: runner14b/ and runner14c/RUNNER_NOTES.md.
