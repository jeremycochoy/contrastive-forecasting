# Runner notes: 3Sphere@1 and 3Clean@1 on cf-528h (run_brief_lalign1.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run3/run_brief_lalign1.md (2026-12-26 02:08 UTC). Orchestrators: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer starts, each score) and `orchestrate:
jeremycochoy/contrastive-forecasting#513 [590f85]` (each 32,768 score).

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| 3sphere1 | ..._noteacher_lalign1_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k | 33e5df3d | run3sphere_lalign1.env of dafe30ac | 10 20 40 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |
| 3clean1 | ..._noteacher_lalign1_sigregh0_..._sigregresprespherec073_sigregf1_b64_fb64_d2z80k | 0ba21599 (= 6ca9d28a) | run3clean_lalign1.env of dafe30ac | 10 20 40 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

The change of the brief: `--align-weight 0.25`, thus the coefficient of L_align is 1 (POOLED_WEIGHT 4 x 0.25; train.py:614 of
33e5df3d, train.py:657 of 0ba21599: `total + POOLED_WEIGHT * args.align_weight * terms["l_align"]`) in place of 40.

## Box

- The ranking (offers5.py = offers4.py of runner4; logs/offers_first.txt; 02:09 UTC): 2, 3 and 4 GPUs of 32 GB or more, disk
  1,050 GB. A head holds about 25.2 GB and a trainer 6.8 GB (runner3b), thus on an RTX 5090 (32,607 MiB) a head and a trainer do
  not fit together. My estimate of the job (the old rates: run 3b 12.1 steps/s and a head about 37 min on an RTX 5090, 3Clean
  7.25 steps/s on an RTX PRO 6000 S, a score 1 to 3.3 GB and some minutes):
  - 2 x RTX 5090, Finland (offer 65791007, machine 160743): 2.84 USD/h with the disk, about 6.5 h: about 21 USD with the download.
    The heads wait until the end of the trainers (about 2 h late), against the brief ("at once, as the saves come").
  - 4 x RTX 5090, Finland (offer 65790998, the same machine): 4.71 USD/h with the disk, about 4.5 h: about 24 USD. Trainers on
    GPUs 0 and 1, heads and scores on GPUs 2 and 3 at once. Taken (the brief: about the same price, take the faster one).
  - The other offers cost more (2 x RTX PRO 6000 S Texas about 29 to 34 USD; 4 x RTX 5090 Taiwan about 24 USD with a copy of 3.6 h).
- cf-528h = vast 68034253, offer 65790998, machine 160743 (the machine of cf-528f), Finland, 4 x RTX 5090 (32,607 MiB), 128
  threads (cgroup quota 61.4), 503 GB RAM, AMD EPYC 9334. 4.2194 USD/h + disk 1,050 GB 0.4861 USD/h = 4.7055 USD/h; download
  2.6 USD/TB. ssh -p 19259 root@82.141.118.45. Rented 02:11:20 UTC (rent5.sh = rent4.sh, logs/rent_cf-528h.log). Image
  pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime (as runs 1 to 3d). Credit 70.30 USD at 02:10 UTC.
- Disk test before the copy (box/first_look.sh, logs/box_first_look_cf-528h.txt): 2 KIOXIA KCD8XRUG3T84 (enterprise NVMe), write
  4.8 GB/s, read (O_DIRECT) 4.3 GB/s, random 64 KB O_DIRECT QD1 11,356 IO/s (744 MB/s), io.pressure 0.
- Tonk (logs/tonk_*_cf-528h*.txt): machine cf-528h did:key:z6Mk9UW8SyWnV7p3HwcaCc3Aimz9qPZDL5QTLVMu3DFqVLZR; gpu-booking GPU 0
  did:key:z6MkBmQJCXaJ7H1iLavpJ9QxDH3iRAHAGTgFhCgSeA6PTFLW, GPU 1 did:key:z6MkEpSdkVYWaHMYJFm54vuKYgsZWaeTjtbJSZCfLUQeYPMX,
  GPU 2 did:key:z6MkAEbeqRf4utjCGEkoXVVhLCCGRrovCkbhfafAafNTSZta, GPU 3 did:key:z6MkDM1ce93sE54bzZkzYCcrFApbVZYRhW6N6sjd15FC8mhs
  (`tonk retract gpu-booking <id>`, then `tonk retract machine <id>`).
- Destroy at the end by hand: `vastrun-destroy 68034253 cf-528h`, after the last score of each run on elisa and each save in S3
  (sizes and md5). Then retract the Tonk entries.

## Before the trainers

- Copy: copy_gift_anon.sh (main, 16 workers) + copy_gift_part.sh part_a and part_b (16 workers each; the folder lists of
  runner4: logs/copy_part_a.txt, copy_part_b.txt), from 02:13 UTC. About 580 MB/s.
- Base: setup_box5.sh (= setup_box4.sh, logs/setup_box5.log): gcc; GIFT-Eval data md5 match; imports rc 0; code 33e5df3d tree md5
  4045c5bf525f603d15093bdd087b6c3a and 0ba21599 b0c31720abd543c06440ab078279edd9: MATCH on the box. The tree of 6ca9d28a and of
  dafe30ac (git archive, no reports/, paper/, experiments/) has the same md5 b0c31720... as 0ba21599.
- Run folders (make_run5.sh, logs/make_run5_<tag>.log, box_run5/): the 7 scripts and score.env of the base folder unchanged
  (3sphere1: box_run/<run 3b>/, 3clean1: box_run4g/<3Clean>/). run.env = the base run.env with RUN and FLAGS of the dafe30ac env
  (+ --data-root /workspace/gift), STOPS 10 20 40 80, MAX_HEADS=4, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/<tag>.
- Args checks (args_check5.py = args_check4.py with the new ALLOWED, logs/args_check_<tag>.txt): PASS. 3sphere1 against run 3b
  (code 33e5df3d): only align_weight (10.0 -> 0.25) and run_name, 74 args equal. 3clean1 against 3Clean (code 0ba21599): only
  align_weight (10.0 -> 0.25) and run_name, 78 args equal. Both: 369,611 parameters.
- GPU tests (gpu_tests5.sh = gpu_tests4.sh, each with a compile cache of its own, 02:17 to 02:22 UTC, during the copy):
  33e5df3d on GPU 0: test_kernels 128 passed, test_sigreg_residual 11 passed. On GPU 2: test_kernels 128 passed,
  test_sigreg_residual 1 failed of 11: the known flaky test test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_
  variances (matched 0.7611, variance 1 0.7487). Runner3b found it on 2026-12-25 (L.projections draws with no seed; 14.5 % of the
  draws fail); the orchestrator then: do not stop, it tests no code path of the run. 3 new runs of the file on GPU 2: 11 passed
  each (logs/gpu_tests/gpu_tests_33e5df3d_gpu2_rerun<n>.log). 0ba21599 on GPUs 1 and 3: test_kernels 128, test_sigreg_residual
  18 (that version of the test has a seed), test_sigreg_f 9 passed.
- The queue: jobs5.py = jobs4.py with score-only slots (jobs5.json: slots 4 and 5 on GPUs 2 and 3 start only scores; the other
  slots start a head first). A score holds 1.0 to 3.3 GB (cf-528f), a head 25.2 GB: together 28.5 GB of 32.6 GB. Trainers: slot 0
  (GPU 0) 3sphere1, slot 1 (GPU 1) 3clean1. A test on elisa with fake run folders (test_jobs5/make_fake.sh): the trainers on
  GPUs 0 and 1, the heads first on the free GPUs, the 3 scores of each stop on the score slots, 4 heads and 12 of 12 scores for
  each run, then QUEUE END.
- start5.sh (logs/start5.log): the base, the GPU tests, the copy and its check, the run folders, the queue, the 2 trainers (the
  environment, the GPU, loss = 1 x l_align + the SIGReg terms on the first CSV rows), the pullers (pull5.sh, a poll each 120 s).

PR comment drafts: /home/jupyter/cf_runs/cf-528/runner5_drafts/ (never in the report folder).

## Run

- 02:43:40 UTC: the copy ends (925 GB in 30 min, 509 MB/s; main, part_a and part_b rc 0). 02:45:37 UTC: COPY CHECK PASS
  (check_local_copy.py --sha256, 32 workers): 6,370 of 6,370 files with the size and the sha256 of the Hub (1.1 min).
- 02:45:4x UTC: the run folders on the box (md5 of the tree on both sides: 3sphere1 480388ab..., 3clean1 afe3b360...).
  02:45:52 UTC: QUEUE START (jobs5.py pid 18740), then the files go.
- 02:46:50 UTC: TRAINER START of both (run.sh). 3sphere1: GPU 0, PID 19039. 3clean1: GPU 1, PID 19029. The environment of each
  (CUDA_VISIBLE_DEVICES, HF_HUB_OFFLINE=1, 4 threads, expandable_segments, TORCHINDUCTOR_CACHE_DIR of the tag) and nvidia-smi: ok.
  On the first 5 CSV rows, loss = 1 x l_align + the SIGReg terms: max relative gap 8.25e-08 (3sphere1) and 6.24e-08 (3clean1)
  (logs/start_checks_<tag>.txt). In the old 3Clean CSV, step 1: loss 220.71 = 40 x l_align + the 6 SIGReg terms.
  The start script printed 3 times "[: too many arguments": the CSV row count of the wait loop before the first row (grep -c
  and echo 0 give 2 words). The loop waits again: no effect.
- Rates (02:50 UTC): 3sphere1 9.84 steps/s, GPU 0 78 %, 6,837 MiB. 3clean1 7.9 steps/s, GPU 1 92 %, 8,277 MiB. CPU 92 % idle.
- Tonk: the 4 GPU bookings in the state running (GPU 0 PID 19039, GPU 1 PID 19029, GPUs 2 and 3 jobs5.py 18740).
- Messages: the box and its price (02:14 UTC), the trainer starts (02:51 UTC) to the cf#528 orchestrator.
- 03:05:49 UTC: HEAD START 3sphere1 10k on GPU 2 (24,849 MiB; 7.0 steps/s after the compile). 03:09:49 UTC: HEAD START
  3clean1 10k on GPU 3. CPU 89 % idle, io.pressure 0.
- 03:0x UTC, the cf#528 orchestrator: "Destroy cf-528h right after the last score and the md5 and S3 checks, with no idle time.
  When the trainers end, put the 80k heads of both runs on free GPUs at once." jobs5.py does the second part (a free GPU takes
  the next head; the loop runs each 60 s). For the first part: end5.sh (started 03:09:46 UTC, pid 2652020, logs/end5.log) waits
  for QUEUE END, then: run.end of each run (4 heads, 12 of 12 scores), FINAL, PULL END of each puller (0 mismatch), audit_s3.py
  of each run (exit 0), fetch_box_logs5.sh (0 mismatch), the final pairs to permanent/ (md5 = md5_record.tsv), then
  `vastrun-destroy 68034253 cf-528h` and the Tonk retracts. A failed check: END ABORT, no destroy.
- Each head took 37 to 42 min (6.9 steps/s on 3sphere1, 5.8 on 3clean1, with a score on the same GPU for some minutes); each
  score about 6 min. The 10k scores ended 03:48 to 04:08 UTC, the 20k scores 04:31 to 04:50 UTC (logs/scores_sent.tsv: the
  scores sent to the orchestrators).
- 05:05:13 UTC: the trainer of 3sphere1 ends at 80k (code 0; the 80k pair and the final pair). supervise.sh ended 60 s later
  (stop_at.sh wrote the file stop after the trainer end: one more sleep of 60 s), thus TRAINER END at 05:07:00 UTC.
  05:07:00 UTC: HEAD START 3sphere1 80k on GPU 0, and the 3 scores of 3sphere1 40k at once (slots 4 and 5, and GPU 2).
- 05:0x UTC: one watcher (wait5.sh) started and stopped by error in one of my commands; its state file then held 42 of 42 box
  lines: no event line lost (the last lines were start lines, which the watcher skips).
- The 40k scores ended 05:12 to 05:20 UTC. 05:35:22 UTC: the trainer of 3clean1 ends at 80k (code 143: the SIGTERM of
  stop_at.sh after the 80k pair loaded; the final pair exists). 05:36:04 UTC: HEAD START 3clean1 80k on GPU 1, at once.
- Both trainers: 80,000 CSV rows, last step 80,000, 0 nan or inf; the 80k pair and the final pair.
- 05:36 UTC: one more watcher started by error with "&" (not a task of the harness): stopped by its PID 4107854 after 10 s; the
  state file then held 54 of 54 box lines (the last 2 lines: TRAINER END, seen, and a start line). No event line lost.
- The 80k scores: 3sphere1 05:49 to 05:52 UTC (RUN END 05:52:06 UTC, 4 heads, 12 of 12 scores), 3clean1 06:18 to 06:20 UTC
  (RUN END 06:20:10 UTC, 4 heads, 12 of 12 scores). QUEUE END 06:20:10 UTC.
- end5.sh (logs/end5.log): END CHECK 1 06:20:19 UTC (run.end of both). PULL END 3clean1 06:20:29 UTC, 3sphere1 06:20:50 UTC: 182
  files on elisa each, 0 mismatch; 46 .pth files on elisa and 46 in S3 each. audit_s3.py (logs/audit_s3_<tag>.txt): 46 of 46
  files of each run, 0 problems. fetch_box_logs5.sh (logs/box/): 27 files, 0 mismatch. The final pairs in permanent/
  (<run>_<tag>_80k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv).
- 06:21:55 UTC: cf-528h destroyed (`vastrun-destroy 68034253 cf-528h`, rc 0, logs/destroy_cf-528h.log): uptime 4 h 10 min,
  17.60 USD, plus about 2.4 USD of download (924 GB at 2.6 USD/TB). 1 min 45 s from the last score to the destroy.
  vastrun-status: no instance. Tonk: the 4 GPU bookings and the machine retracted, 0 entries of cf-528h left.
  vastrun-balance: 40.86 USD at 06:22 UTC.
- The 24 scores (logs/scores_sent.tsv) went to the cf#528 orchestrator as they came; the 8 scores of context 32,768 also to the
  cf#513 orchestrator.
