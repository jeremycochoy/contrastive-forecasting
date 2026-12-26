# Runner notes: cf#528 run 3b (run_brief_r3b.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run3/run_brief_r3b.md (2026-12-25 07:45 UTC). Orchestrator: SendMessage
to `orchestrate: jeremycochoy/contrastive-forecasting#528`. Go: PR #529 comment 8060118656, code 33e5df3d (against run 3,
5271b73a: train.py and tests/test_sigreg_residual.py only). FLAGS: scripts/run3b.env of 33e5df3d.
Run: timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k

## Box

- cf-528d = vast 67894569, machine 150656, 2 x RTX 5090 (32,607 MiB), Denmark, 1.9593 USD/h with the 1,050 GB disk, download
  2.54 USD/TB. ssh -p 40322 root@91.226.144.238. CPU quota 30.7 (cgroup v1), nproc 32 (Ryzen 9 9950X), 125 GB RAM.
  torch 2.9.1+cu130 (the kit image for Blackwell, as runs 1 to 3).
- Rented 08:14:50 UTC with `vastrun-forward --force create instance 61619809 --ssh --direct --disk 1050 --label cf-528d --image
  pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime` (vastrun-kit#45 is still open: vastrun-provision has --disk 60 only), then the
  kit functions boot.wait_for_boot, ssh.attach_ssh_key, ssh.wait_for_ssh (logs/rent_cf-528d.log), and `vastrun-rename 67894569
  cf-528d --force`. The ranking: offers_total.py (logs/offers_2gpu_32gb.txt): 15.3 USD for the job, the lowest of the GPUs of
  32 GB or more.
- The first box, cf-528c = vast 67891510 (2 x RTX 4090, the Netherlands, 1.2011 USD/h, rented 07:52 UTC): the lowest total of
  all the offers (logs/offers_2gpu.txt), but a head of the protocol holds about 25,150 MiB (run 1 on the RTX 5090 of cf-528a:
  24,834 to 25,154 MiB; run 3 on cf-528b: 24,863 to 25,183 MiB), more than the 24,564 MiB of an RTX 4090. Its GPU tests passed
  (logs/cf-528c/). Destroyed by hand at 08:17 UTC (`vastrun-destroy 67891510 cf-528c`): 25 min, 0.52 USD, plus the download of
  about 365 GB (about 1.4 USD).
- Destroy at the end by hand: `vastrun-destroy 67894569 cf-528d`, after the last score on elisa and each save in S3 (sizes and
  md5). Then retract the Tonk entries.
- Tonk: machine cf-528d did:key:z6Mk5yTWoGYZ6wcqnPrXxr886szjYpTbSiEDCZvHh6EYxdTs; gpu-booking GPU 0
  did:key:z6MkHzRCZNJD3byRiD757vfwbotXpxW283BQkUqisJXomZeT, GPU 1 did:key:z6MkDcQVLeQKGDw2EypVzvuUPDP1px33Q3LzU6PTQk3gFUrJ.
  (`tonk retract machine <id>`, `tonk retract gpu-booking <id>`.) The cf-528c entries are retracted.

## Before the trainer

- Copy: copy_gift_anon.sh (main, 16 workers) + copy_gift_part.sh part_a and part_b (16 workers each), from 08:16 UTC, about
  770 MB/s together. Then start_box.sh step 1 runs check_local_copy.py --sha256.
- Base: setup_box3b.sh 33e5df3d (logs/setup_box3b_cf-528d.log): gcc, GIFT-Eval data md5 match, imports, code tree md5
  4045c5bf525f603d15093bdd087b6c3a MATCH. code_5271b73a (run 3) on the box too, for the speed check only (md5 0daabdac... MATCH).
- args_check.py: PASS (logs/args_check.txt): against run 3 only residual_variance (0.73 -> 0.72) and run_name differ, 74 equal.
- GPU tests of 33e5df3d (gpu_tests_box3b.sh, 08:20 to 08:24 UTC): GPU 0: test_kernels 128, test_sigreg_batch 10,
  test_sigreg_time 6, test_sigreg_residual 11: all pass. GPU 1: the same, but 1 failed of test_sigreg_residual:
  test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances (matched 0.7543, variance 1 0.7539).
  The cause: the test seeds z, but L.projections draws a from the global torch generator, with no seed. 6 new runs of the
  file (logs/residual_test_repeat.txt): GPU 0 1 failed of 3, GPU 1 0 failed of 3. On the elisa CPU with 200 seeds of a
  (logs/residual_test_rate.txt): "matched < variance 1" fails 29 of 200 (14.5 %), "matched < variance 0.5 c" 0 of 200. A
  flaky test (the same test in 5271b73a), not a fault of the GPU or of the code. Facts sent to the Orchestrator. Its answer
  (08:3x UTC): do not stop; the test draws its projections with no seed, and 0.73 and 1 are too near for 64 samples; it tests no
  code path of the run; the Orchestrator fixes the test in a new commit with tests only; the run keeps the code of 33e5df3d.
- Speed (speed_synth3b.sh, GPU 0, synthetic rows, during the copy; logs/speed_summary.txt): run 3b (33e5df3d) 10.15 steps/s,
  peak 6,800 MiB; run 3 (5271b73a) about 10.3 steps/s, 6,798 MiB; run 3 on cf-528b 7.95 steps/s, 6,811 MiB. More than half of
  run 3, and the memory fits.
- Copy (box_logs3b/): 925 GB in 22 min, 727 MB/s (main 08:16 to 08:38 UTC; part_a 19 min, part_b 22 min). Copy check
  (start_box.sh, check_local_copy.py --sha256): PASS, 6,370 of 6,370 files with the size and the sha256 of the Hub (08:40 UTC).

## Run

- 08:40:52 UTC: TRAINER START on GPU 0 (PID 14531, supervise.sh 14473, jobs_box.sh 14590, pull.sh on elisa). First lines =
  [S64]. Stop rule: only a NaN or an inf. 12.1 steps/s on real rows (run 3 on cf-528b: 9.1), GPU 0 97 %, 6,836 MiB.
  Step 1: l_align, sigreg_e, sigreg_t and sigreg_batch = run 3; sigreg_residual 17.953035 (run 3: 17.812445: the sphere of the
  fix). No sigreg_h in the CSV.
- The sphere references (logs/residual_variance_ref.csv, residual_variance.py of 33e5df3d): c / h squared per coordinate /
  cos(h, f): [S64] 1k 1.0576 / 1.0223 / 0.1084, 5k 1.1517 / 1.0069 / 0.2392; run 3 1k 0.3385 / 1.0816 / 0.8132, 5k 0.0459 /
  2.6001 / 0.9766 (80k: 0.0029 / 2.3832 / 0.9986; [S64] 80k: 0.6537 / 0.9715 / 0.6593).

PR comment drafts: /home/jupyter/cf_runs/cf-528/runner3b_drafts/ (never in the report folder).
- 08:52 UTC: the 1k and 5k checks (logs/check_5k.txt, logs/latent3b.log). At 5k: L_align 0.2989 (4k: 0.2778); cosines 0.30 /
  0.48 / 0.24; R2 0.34; on the sphere c 0.21 (target 0.72), mean square of h 1.13, cos(h, f) 0.89. Rate 12.1 steps/s. PR comment
  8061563217, message sent.
- 09:35 UTC: 10k ts 1.6413 / 1.1202; cosines 0.30 / 0.38 / 0.26, R2 0.12; on the sphere c 0.31, mean square of h 1.25, cos(h, f)
  0.84. The 10k head held 24,850 MiB on GPU 1 (32,607 MiB). PR comment 8062470507, message sent.
- The surprise: the mean square of h per coordinate grows: 1.13 (5k), 1.25 (10k), 3.03 (20k). The references at the same stops
  (logs/residual_variance_ref2.csv, residual_variance.py of 33e5df3d): run 3 2.47 (10k), 2.41 (20k); [S64] 0.97, 0.98. At 20k: c
  0.28, cos(h, f) 0.85, cosines 0.48 / 0.53 / 0.50. Facts sent to the Orchestrator; the run does not change.
- 09:4x UTC: the scale of h between the stops (logs/residual_variance_between.csv): the mean square of h per coordinate 2.79
  (15k), 8.94 (25k), 10.79 (30k), 13.08 (35k); c 0.23 to 0.25; cos(h, f) 0.87 to 0.88. The loss terms by 5k:
  logs/terms_by_5k.txt (level from 10k to 40k). Facts sent to the Orchestrator.
- 09:4x UTC, the Orchestrator (a decision of the cf#513 orchestrator, under the full autonomy of the user for run 3): stop the
  trainer of run 3b right after its next save (45k); keep cf-528d and its data; the heads and the scores of 10k, 20k and 40k
  finish on GPU 1; no stops 60k and 80k; then run 3c on GPU 0.
- 09:50:35 UTC: TRAINER STOP after the 50k save. The 45k save was already written (09:43:25) when the message came, thus the
  stop came after the next save: a second stop_at.sh with STOP_K=50 (logs/stop_at_50k.log of the run folder) wrote the file
  stop and sent SIGTERM (code 143; the losses CSV ends at step 50,119). supervise.sh: "stop file, end".
- 09:50:34 UTC: the GPU-0 hold of run 3b: logs/gpu0.job = "hold - - 24225" (a sleep 86400) in place of "trainer - - 14473":
  jobs_box.sh of run 3b starts no job on GPU 0 (run 3c trains there). No script changed. handoff_gpu1.sh of run 3c (runner3c/)
  ends this hold after the last GPU-1 job of run 3b; then the queue of run 3b writes QUEUE END.
- The scale of h at the last saves (runner3c/logs/residual_variance_ref.csv): 11.92 (40k), 12.61 (45k), 13.13 (50k).
- 10:05 UTC (the second order of the Orchestrator): claims for the 6 scores at the contexts 8,192 and 1,024 (10k, 20k, 40k) in
  logs/claims/: jobs_box.sh starts none of them. GPU 1 goes to run 3c after the 40k ts score (handoff_gpu1_v2.sh of runner3c).
  leftover3b.sh of runner3c runs the 6 scores on GPU 0 after the trainer of run 3c, then ends the GPU-0 hold 24225.
- 10:15:50 UTC: 20k ts 1.6095 / 1.1044; cosines 0.48 / 0.53 / 0.50, R2 0.09; on the sphere c 0.28, cos(h, f) 0.85; the mean
  square of h 3.03 (mean vector 1.15, variance 1.88). PR comment 8063268690, message sent. The 45k and 50k saves and their
  optimizer files: on elisa and in S3 (md5_record.tsv, s3_record.tsv). 10:16 UTC: HEAD START 40k on GPU 1.
- 10:49:51 UTC: HEAD END 40k. 10:55:51 UTC: 40k ts 1.4389 / 0.9797. 10:56:20 UTC: handoff_gpu1_v2.sh ended (3 heads, 3 ts
  scores ok, GPU 1 free): GPU 1 goes to run 3c.
- 11:55:20 UTC: leftover3b.sh (runner3c) starts the 6 scores on GPU 0: SCORE START 10k ts_c8192 (the lines in logs/events.log).
- 12:12:09 UTC: the last of the 6 scores (40k ts_c1024). 12:12:52 UTC: QUEUE END (heads 10k, 20k, 40k; 9 scores ok). 12:16 UTC:
  the file FINAL for pull.sh.
- 12:20:01 UTC: PULL END: 143 files, 2 mismatch: the stale elisa copies logs/gpu0.job and gpu1.job (as in runs 1 to 3), removed;
  CHECK_ONLY=1 pull.sh: 141 files, 0 mismatch. audit_s3.py: 30 files, 0 problem. 12:2x UTC: collect.sh, commit c78ad675.
- 13:39 UTC: cf-528d destroyed by hand after run 3c (runner3c/RUNNER_NOTES.md): 5 h 24 min, 10.59 USD for runs 3b and 3c.
- 13:5x UTC (the run review, comment 8067729761, through the Orchestrator): results/<run 3b>/residual_variance_parts.csv = the
  header and the run3b rows of runner3c/logs/residual_variance_ref.csv, with no change of a value: residual_variance.py of
  c9239c99 (the mean square of h with its 2 parts, the mean vector and the variance) on each save of run 3b, 1k to 50k (45k:
  12.6079, mean vector 6.3308; 50k: 13.1319, mean vector 6.6211). No 50k head and no 50k score: run 3b stopped by decision.
