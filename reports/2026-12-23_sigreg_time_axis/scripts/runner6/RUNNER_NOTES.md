# Runner notes: RSphere λ=1/41 at c = 1.44 on cf-528i (run_brief_c144.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run5/run_brief_c144.md (2026-12-26 21:1x UTC). Orchestrators: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528` (the box, the trainer start, each score) and `orchestrate:
jeremycochoy/contrastive-forecasting#513 [590f85]` (each 32,768 score). The user agreed on the details on 2026-12-26.

| Tag | Run (on disk) | Code | FLAGS | Stops | Box folder | Elisa folder | S3 prefix (model.artifacts) |
|---|---|---|---|---|---|---|---|
| c144 | ..._noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k | 33e5df3d | rsphere_c144.env of ab2ef11d | 10 20 40 60 80 | /workspace/cf528/<run> | cf-528/<run> | manual/cf_runs/cf-528/<run>/ckpt |

The change of the brief: `--residual-variance 1.44` in place of the default 0.72 (c, the target variance of each coordinate of
r = sphere(h_{t+1}) - f_t). Each weight of the loss stays: loss = 40 x l_align + sigreg_e + sigreg_t + sigreg_batch +
sigreg_residual (train.py:614 of 33e5df3d: `total + POOLED_WEIGHT * args.align_weight * terms["l_align"]`, 4 x 10).

All scripts read box.env (rent6.sh writes it): ID, LABEL, B (user@host), P (port). The other scripts are those of runner5 with
the names of runner6, one run (c144) and 2 GPUs.

## Box

- The ranking (offers6.py = offers5.py; logs/offers_first.txt, logs/offers_details.txt; 21:13 to 21:17 UTC): 2 and 3 GPUs of
  32 GB or more, disk 1,050 GB, CPU 24 or more, RAM 64 GB or more. The hours: 0.2 h + the copy + 2.9 h of work (WORK_H 2.175 at
  the speed 0.75 of an RTX 5090). Why 2.9 h on any 5090 box: with one trainer, the 4 heads of 10k to 60k on GPU 1 (about 36 min
  each, run 3b on cf-528d) set the end, not the trainer. A 3rd GPU saves about 12 min only (the 80k head becomes the end).
  - The SPEED table of offers6.py gives an RTX PRO 6000 S 1.33 x the speed of an RTX 5090. For this model the data says the
    opposite: run 3 9.1 steps/s on cf-528b (2 x PRO 6000 S, EPYC) and run 3b 12.1 steps/s on cf-528d (2 x 5090, Ryzen 9 9950X);
    a head about 37 min on both, and 2 heads on one 96 GB GPU each get half the rate (cf-528g). Thus no PRO 6000 offer is faster.
  - 2 x RTX 5090, Finland (offer 65791000, machine 160743, the machine of cf-528f and cf-528h): 2.3528 USD/h with the disk,
    about 3.8 h: about 11.4 USD with the download. The lowest total and the fastest 5090 offer (copy about 0.7 h). Taken.
  - 2 x RTX 5090, British Columbia (offer 65021960): about 11.8 USD, but a copy of about 1.6 h (1,851 Mbps). 2 x PRO 6000 Max-Q,
    Switzerland: about 12.6 USD in the list, more with the real speed. 3 x RTX 5090, British Columbia: about 15 USD.
- cf-528i = vast 68198612, offer 65791000, machine 160743, Finland, 2 x RTX 5090 (32,607 MiB), AMD EPYC 9334 (cgroup quota 30.7),
  126 GB RAM in the offer, disk 1,050 GB. 1.8667 USD/h + disk 0.4861 USD/h = 2.3528 USD/h; download 2.6 USD/TB.
  ssh -p 2248 root@82.141.118.45. Rented 21:18:29 UTC, ssh at 21:21:24 UTC (rent6.sh = rent5.sh + box.env,
  logs/rent_cf-528i.log). Image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime (as runs 1 to 3d and cf-528h). Credit 40.57 USD
  at 21:18 UTC.
- Disk test before the copy (box/first_look.sh, logs/box_first_look_cf-528i.txt): 2 KIOXIA KCD8XRUG3T84 (enterprise NVMe), write
  4.9 GB/s, read (O_DIRECT) 4.2 GB/s, random 64 KB O_DIRECT QD1 11,385 IO/s (746 MB/s), io.pressure 0.
- Tonk (logs/tonk_*_cf-528i*.txt): machine cf-528i did:key:z6Mk9N6GhL2cGEPWR6bhxmAVTDpN1KYv37cPRVoAtop4d9Xu; gpu-booking GPU 0
  did:key:z6MkB7nDjtEH5EiiyUArnhzvrbfkNoejDFB9NLZ3TDorwQzy, GPU 1 did:key:z6Mk8B4sPY98PrzapnzZBmDSSsYmMdFZo7zenZTNt4qQgCxS
  (`tonk retract gpu-booking <id>`, then `tonk retract machine <id>`).
- Destroy at the end by hand (end6.sh): `vastrun-destroy 68198612 cf-528i`, after the last score on elisa and each save in S3
  (sizes and md5). Then retract the Tonk entries.

## Before the trainer

- Copy: copy_gift_anon.sh (main, 16 workers) + copy_gift_part.sh part_a and part_b (16 workers each; the folder lists of
  runner4: logs/copy_part_a.txt, copy_part_b.txt), from 21:22 UTC. About 620 MB/s.
- Base: setup_box6.sh (= setup_box5.sh with box.env, logs/setup_box6.log): gcc; GIFT-Eval data md5 match; imports rc 0; code
  33e5df3d tree md5 4045c5bf525f603d15093bdd087b6c3a: MATCH on the box (21:23 UTC).
- Run folder (make_run6.sh, logs/make_run6_c144.log, box_run6/): the 7 scripts and score.env of box_run/<run 3b>/ unchanged.
  run.env = the run.env of run 3b with RUN and FLAGS of rsphere_c144.env of ab2ef11d (+ --data-root /workspace/gift), and
  TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/c144. STOPS 10 20 40 60 80 and MAX_HEADS=2 are the lines of run 3b.
- Args check (args_check6.py = args_check5.py with the new ALLOWED): PASS on elisa (logs/args_check_c144_elisa.txt) and on the
  box (logs/args_check_c144_box_dry.txt; start6.sh does it again: logs/args_check_c144_box.txt). Against the run.env of run 3b,
  code 33e5df3d: only residual_variance (0.72 -> 1.44) and run_name differ, 74 args equal. 369,611 parameters.
- GPU tests of 33e5df3d (gpu_tests6.sh = gpu_tests5.sh, each GPU with a compile cache of its own, 21:23 to 21:29 UTC, during the
  copy; logs/gpu_tests/): GPU 1: test_kernels 128 passed, test_sigreg_residual 11 passed. GPU 0: test_kernels 128 passed,
  test_sigreg_residual 1 failed of 11: the known flaky test test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_
  variances (matched 0.7725, variance 1 0.7538). 5 new runs of the file on GPU 0 (the brief: "run the file again, and do not
  stop for it"): runs 1, 2, 4 and 5 passed, run 3 failed on that test only (matched 0.7728, variance 1 0.7660). start6.sh
  accepts it (the rule of runner6: each failed run has that one failure only, and 3 or more new runs pass). The start6 event
  line "rc 0 on GPUs 0 and 1" is short for this result.
- The queue: jobs6.py = jobs5.py with its own file names. jobs6.json: slot 0 = GPU 0 (the trainer, then heads and scores), slot
  1 = GPU 1 (heads first), slot 2 = a score-only slot on GPU 1 (a head 25.2 GB + a score 1.0 to 3.3 GB < 32.6 GB). A test on
  elisa with a fake run folder (test_jobs6/make_fake.sh): the trainer on GPU 0, at most one head on each GPU, the scores on the
  score slot, 5 heads and 15 of 15 scores, then RUN END and QUEUE END.
- start6.sh (logs/start6.log): the base, the GPU tests, the copy and its check, the run folder, the args check on the box, the
  queue, the trainer (the environment, the GPU, --residual-variance 1.44, loss = 40 x l_align + the SIGReg terms on the first
  CSV rows), the puller (pull6.sh, a poll each 120 s).

## Run

- 21:50:03 UTC: the copy ends (925 GB in 28 min, 554 MB/s; main, part_a and part_b rc 0). 21:51:45 UTC: COPY CHECK PASS
  (check_local_copy.py --sha256, 32 workers): 6,370 of 6,370 files with the size and the sha256 of the Hub (1.1 min).
- 21:51:48 UTC: the run folder on the box (md5 of the tree on both sides: 460655f2...). 21:51:57 UTC: ARGS CHECK PASS on the box
  (logs/args_check_c144_box.txt). 21:52:05 UTC: QUEUE START (jobs6.py pid 12336), then the file go.
- 21:53:02 UTC: TRAINER START (run.sh) on GPU 0, PID 12511 (supervise.sh 12423). The environment (CUDA_VISIBLE_DEVICES=0,
  HF_HUB_OFFLINE=1, 4 threads, expandable_segments, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/c144) and nvidia-smi: ok.
  The command has --residual-variance 1.44. On the first 5 CSV rows, loss = 40 x l_align + the 4 SIGReg terms: max relative
  gap 1.38e-07 (logs/start_checks_c144.txt).
- Against the CSV of run 3b: at step 1 each term is equal (the same seed, rows and init), but sigreg_residual (run 3b 17.953,
  c144 12.724), and loss differs by that term only (154.335 - 17.953 + 12.724 = 149.106). Thus only c changes.
- 21:55 UTC: 9.8 steps/s (ETA 2.3 h), GPU 0 85 %, 6,837 MiB (3sphere1 on the 4-GPU offer of this machine: 9.84 steps/s).
- 21:56 UTC: the 0k and 1k pairs on elisa and in S3 (md5 = box). Tonk: the machine and the 2 GPU bookings in the state running
  (GPU 0 PIDs 12511 12423, GPU 1 jobs6.py 12336).
- Messages: the box and its price (21:22 UTC), the trainer start (21:56 UTC) to the cf#528 orchestrator.
- 22:12:01 UTC: HEAD START 10k on GPU 1 (24,849 MiB; 7.0 steps/s alone, 4.7 steps/s with a score on the same GPU). 22:49:03 UTC:
  HEAD END 10k. A score of context 32,768 takes about 13 min next to a head (as on cf-528h), the other contexts about 6 min.
- The 10k scores: 23:02 UTC (32,768), 23:09 UTC (8,192), 23:15 UTC (1,024), sent to the cf#528 orchestrator as they came
  (logs/scores_sent.tsv, score_line6.py). The 10k score of context 32,768 also to the cf#513 orchestrator.
- 23:32 UTC, the cf#528 orchestrator: "Send each score only to me from now on, and none to cf#513" (the cf#513 orchestrator
  closes cf#513), and one more task before the destroy: GPU tests of a new commit on the box. Thus end6.sh starts only after
  those tests.
- 23:32:06 UTC: HEAD END 20k (GPU 1); the 40k head then on GPU 1. The 20k scores: 23:45 UTC (32,768), 23:51 UTC (8,192),
  23:57 UTC (1,024), sent to the cf#528 orchestrator only.
- 23:4x UTC, the task of the cf#528 orchestrator: the full test suite of 108cd141 (the merge of origin/experiments, #527, into
  the #528 branch; now the head of origin/feature/contrastive-forecasting-528) on one GPU next to a head, with a compile cache of
  its own, then the counts, then the destroy. The code tree: setup_box6.sh with SKIP_BASE=1 (the git archive with no reports/,
  paper/, experiments/, plus paper/data/gift_eval/seasonal_naive.csv as in the other code trees): md5 3522a405... on elisa and
  on the box, MATCH. The GPU: GPU 0 next to the 60k head, after the trainer end. GPU 1 held a head and a score (26.9 GB of
  32.6 GB) and its chain of heads sets the end of the run. suite6.sh: the pytest of /workspace/test_venv, -rfEs,
  --continue-on-collection-errors, 4 CPU threads, TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/suite_108cd141, a sampler of
  the GPU memory.
- 00:11:35 UTC: the trainer ends at 80k (code 0; the 80k pair and the final pair; stop_at.sh found no process for its
  SIGTERM). 80,000 CSV rows, last step 80,000, 0 nan or inf. TRAINER END 00:13:09 UTC; HEAD START 60k on GPU 0 at once.
- 00:14:09 UTC: HEAD END 40k (GPU 1), then HEAD START 80k on GPU 1 and the 40k scores on the score slot. 00:14:12 UTC: the suite
  of 108cd141 starts on GPU 0, next to the 60k head (logs/box/logs/suite_108cd141_gpu0.log).
- 00:23:52 UTC: the suite of 108cd141 ends: 654 passed, 2 failed, 3 skipped in 574 s (logs/suite_108cd141_gpu0.log). GPU 0
  memory 24,587 to 27,468 MiB (the 60k head and the tests). No file stopped on a missing module. The 4 GPU test files: no
  failure. Skipped: tests/test_ste_lint.py:50, 56, 85 ("vale is not installed"). Failures (both tests run with --device cpu):
  - tests/test_numbers.py::test_numbers[timestral_contrastive]: `assert False` in check() (a value not within the relative
    5e-5 of the stored numbers).
  - tests/test_synthetic_only.py::test_the_rows_are_those_of_timestral_bit_for_bit[256-8192-shares1-3258e931f9aa029d]: the
    digest 9d82d34bee4acd28, not 3258e931f9aa029d (the case 16 x 256 passes).
  New runs of the 2 tests (logs/box/logs/suite_108cd141_gpu0_rerun_*.log): the same settings: both fail again.
  ATEN_CPU_CAPABILITY=avx2: test_numbers passes, the digest fails. ATEN_CPU_CAPABILITY=avx2, MKL_ENABLE_INSTRUCTIONS=AVX2 and
  NPY_DISABLE_CPU_FEATURES (the AVX-512 features of numpy): both cases of the digest pass. Thus the AVX-512 code paths of the
  EPYC 9334 cause both failures (elisa: AVX2). Box: torch 2.9.1+cu130, numpy 1.26.4, Python 3.11.14. Elisa (rnd venv): torch
  2.9.1+cu128, numpy 2.2.6, Python 3.10.12. Sent to the cf#528 orchestrator at 00:29 UTC.
- 00:34 UTC, the control of the cf#528 orchestrator: the 2 failed tests on the tree of 41b55c427 (origin/experiments, #527,
  without the #528 branch; md5 f211c9b7... on elisa and on the box), with the default CPU paths of the box: the same 2 failures,
  the same wrong digest 9d82d34bee4acd28 (logs/box/logs/suite_41b55c42_gpu0_control.log). Thus the cause is the CPU of the box,
  not the merge. Sent at 00:35 UTC.
- The 40k scores: 00:27 UTC (32,768), 00:33 UTC (8,192), 00:39 UTC (1,024), sent to the cf#528 orchestrator.
- 00:40 UTC: dry runs of 2 parts of end6.sh: audit_s3.py 44 of 44 files, 0 problems (logs/audit_s3_c144_dry.txt);
  fetch_box_logs6.sh 26 files, 0 mismatch. 00:40:13 UTC: end6.sh starts (pid 3683977, logs/end6.log): it waits for QUEUE END.
- 00:50:11 UTC: HEAD END 60k (GPU 0). 00:59:12 UTC: HEAD END 80k (GPU 1). The 60k scores: 00:55 UTC (8,192), 01:00 UTC (1,024),
  01:02 UTC (32,768). The 80k scores: 01:05 UTC (8,192), 01:07 UTC (1,024 and 32,768). 01:07:13 UTC: RUN END (heads 10k 20k
  40k 60k 80k, scores ok 15 of 15) and QUEUE END.
- end6.sh (logs/end6.log): END CHECK 1 01:07:21 UTC. PULL END 01:08:39 UTC: 212 files on elisa, 0 mismatch; 48 .pth files on
  elisa and 48 in S3. audit_s3.py (logs/audit_s3_c144.txt): 48 of 48 files, 0 problems. fetch_box_logs6.sh (logs/box/): 26
  files, 0 mismatch. The final pair in permanent/ (<run>_c144_80k_final.pth and _final_optimizer.pth, md5 = md5_record.tsv).
- 01:09:30 UTC: cf-528i destroyed (`vastrun-destroy 68198612 cf-528i`, rc 0, logs/destroy_cf-528i.log): uptime 3 h 50 min,
  9.04 USD, plus about 2.4 USD of download (924 GB at 2.6 USD/TB). 2 min 17 s from the last score to the destroy.
  vastrun-status: no instance. Tonk: the 2 GPU bookings and the machine retracted, 0 entries of cf-528i left.
  vastrun-balance: 29.17 USD at 01:10 UTC (40.57 USD at 21:18 UTC: 11.40 USD for the job).
- The 15 scores (logs/scores_sent.tsv) went to the cf#528 orchestrator as they came. The 10k score of context 32,768 also went
  to the cf#513 orchestrator, before the change of 23:32 UTC.
