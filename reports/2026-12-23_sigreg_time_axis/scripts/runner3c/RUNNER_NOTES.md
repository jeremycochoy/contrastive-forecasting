# Runner notes: cf#528 run 3c (run_brief_r3c.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run3/run_brief_r3c.md (2026-12-25). Orchestrator: SendMessage to
`orchestrate: jeremycochoy/contrastive-forecasting#528`. Go: PR #529 comment 8062624643, code c9239c99 (against run 3b,
33e5df3d: train.py --sigreg-h-sphere, the tests, residual_variance.py with the 2 parts of the mean square of h, README.md).
FLAGS: scripts/run3c.env of c9239c99 (run 3b with --sigreg-h-sphere true).
Run: timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k

## Box

- cf-528d = vast 67894569 (runner3b/RUNNER_NOTES.md): the box of run 3b, with its copy of GiftEvalPretrain. 1.9593 USD/h.
- GPU 0: the trainer of run 3c (after the stop of run 3b at 50k). GPU 1: the last jobs of run 3b (the heads and the scores of
  10k, 20k and 40k), then the jobs of run 3c. The handoff: handoff_gpu1.sh (this folder; on the box /workspace/runner3c/) holds
  logs/gpu1.job of run 3c, and ends the GPU-0 hold of run 3b after the last GPU-1 job of run 3b. No script of a run folder
  changes.
- Destroy at the end by hand: `vastrun-destroy 67894569 cf-528d`, after the last score of run 3c (and of run 3b at 10k, 20k
  and 40k) on elisa and each save in S3 (sizes and md5). Then retract the Tonk entries (runner3b/RUNNER_NOTES.md).

## Before the trainer

- Code: setup_box3c.sh c9239c99 (logs/setup_box3c.log): tree md5 2783dac8d2a4f4e15575671c0292d131 on elisa and on the box: MATCH.
- GPU tests of c9239c99 on GPU 0 (gpu_tests_box3c.sh, 09:53 UTC): test_kernels 128, test_sigreg_batch 10, test_sigreg_time 6,
  test_sigreg_residual 14: all pass. GPU 1 runs a head of run 3b (25,168 MiB), thus no tests there.
- args_check.py: PASS (logs/args_check.txt): against run 3b only sigreg_h_sphere (absent -> true) and run_name differ, 75 equal.
- The references with the 2 parts of the mean square of h (logs/residual_variance_ref.csv, residual_variance.py of c9239c99):
  run 3b at 1k to 50k (each 5k), [S64] at 1k, 5k, 10k and 20k.
- The trainer logs no gradient norm of the encoder (the losses CSV and train.log have none).

PR comment drafts: /home/jupyter/cf_runs/cf-528/runner3c_drafts/ (never in the report folder).
- Speed (speed_synth3c.sh, GPU 0, synthetic rows, 09:54 to 09:59 UTC; logs/speed_summary.txt): run 3c 11.06 steps/s, peak
  6,818 MiB; run 3b (33e5df3d) 11.10 steps/s, 6,798 MiB.
- Copy check (start_box.sh step 1, check_local_copy.py --sha256): PASS, 6,370 of 6,370 files (10:02 UTC).

## Run

- 10:02:19 UTC: TRAINER START on GPU 0 (PID 27047, supervise.sh 26989, jobs_box.sh 27107, pull.sh on elisa). First lines =
  [S64]. Stop rule: only a NaN or an inf. 12.0 steps/s, 6,878 MiB. GPU 1: logs/gpu1.job = "hold - - 26927"
  (handoff_gpu1.sh, the run-3b GPU-0 hold 24225). Step 1: l_align, sigreg_e and sigreg_residual = run 3b; sigreg_t 14.072187
  and sigreg_batch 14.226553 (run 3b: 14.072208, 14.226569: the terms read sphere(h)). No sigreg_h in the CSV.
- The order on GPU 1: the jobs of run 3b first (the brief), its end at about 11:30 UTC; then the jobs of run 3c. The
  Orchestrator can ask for another order (message of 10:0x UTC).
- 10:0x UTC, the Orchestrator: "Use the second order. Run 3c gets GPU 1 after the 40k score of run 3b at context 32,768
  (about 10:55 UTC). The 6 scores of run 3b at the contexts 8,192 and 1,024 run after the jobs of run 3c that wait at that time."
  The implementation (no script of a run folder changes):
  - 10:05 UTC: claims for the 6 scores in logs/claims/ of run 3b: its queue starts none of them.
  - 10:05:50 UTC: handoff_gpu1_v2.sh (PID 27982) in place of handoff_gpu1.sh (26927, ended): logs/gpu1.job of run 3c =
    "hold - - 27982" until run 3b has its 3 heads, its 3 ts scores and a free GPU 1.
  - 10:06:35 UTC: leftover3b.sh (PID 28165): at step 79,000 of run 3c, logs/gpu0.job of run 3c = "hold - - 28165"; after the end
    of the trainer of run 3c, the 6 scores of run 3b on GPU 0 (score_one.sh of run 3b), then the end of the GPU-0 hold 24225 of
    run 3b, then GPU 0 goes to the queue of run 3c. Log: /workspace/runner3c/leftover3b.log.
- 10:13 UTC: the 1k and 5k checks (logs/check_5k.txt, logs/latent3c.log). At 5k: L_align 0.3215; cosines 0.31 / 0.40 / 0.29;
  R2 0.30; on the sphere c 0.22, cos(h, f) 0.885; the mean square of h 0.85 (mean vector 0.15, variance 0.71). 11.9 steps/s.
  PR comment 8063248171, message sent.
- The scale of h of run 3c (logs/residual_variance.csv): the mean square per coordinate 1.00 (1k), 0.85 (5k), 0.48 (10k),
  0.23 (15k); at 15k mean vector 0.05, variance 0.18; c 0.36, cos(h, f) 0.81. Messages sent (10:2x UTC). The trainer ends at
  about 11:54 UTC (not 12:13).
- 10:56:20 UTC: handoff_gpu1_v2.sh ended. 10:57:16 UTC: HEAD START 10k on GPU 1 (the queue of run 3c), 22,886 MiB.
- 11:0x UTC: the scale of h of run 3c falls on: the mean square per coordinate 0.12 (20k), 0.072 (25k), 0.063 (30k), 0.048 (35k);
  the mean vector 0.020, 0.011, 0.010, 0.004; c 0.24, 0.32, 0.21, 0.27; cos(h, f) 0.88, 0.83, 0.89, 0.86; cosines at 35k 0.16 /
  0.12 / 0.12; R2 at 35k 0.35.
- 11:37:17 UTC: 10k ts 1.4787 / 1.0301. Cosines 0.18 / 0.39 / 0.24, R2 0.29; on the sphere c
  0.37, cos(h, f) 0.80. The scale of h: 0.047 (40k), 0.023 (45k), 0.018 (50k), 0.015 (55k), 0.0079 (60k), 0.0045 (65k). PR comment
  8064956700, message sent (with the 40k ts score of run 3b: 1.4389 / 0.9797). 11:37 UTC: HEAD START 20k on GPU 1.
- 11:53:05 UTC: leftover3b.sh at step 79,259: logs/gpu0.job = "hold - - 28165". 11:54:06 UTC: TRAINER END, code 0, 80k steps
  (the 80k save and the final save). 11:55:06 UTC: supervise.sh "stop file, end". 11:55:20 UTC: the TRAINER END line in
  logs/events.log (leftover3b.sh), then SCORE START 10k ts_c8192 of run 3b on GPU 0.
- 12:18:18 UTC: 20k ts 1.6535 / 1.1284 (on GPU 0, after leftover3b.sh); cosines 0.32 / 0.415 / 0.14, R2 0.36; on the sphere c
  0.24, cos(h, f) 0.88; the mean square of h 0.12. PR comment 8065879659, message sent. At 80k: the mean square of h 0.0019 (mean
  vector 0.0001, variance 0.0018), c 0.26, cos(h, f) 0.87. 12:11 UTC HEAD START 80k (GPU 1); 12:18 UTC HEAD START 40k (GPU 0).
- 12:51:18 UTC: 80k ts 1.5933 / 1.1025 (GPU 1). Message sent. 12:52 UTC: HEAD END 40k (GPU 0).
- 13:34:19 UTC: QUEUE END: 5 heads, 15 of 15 scores ok. 13:35 UTC: the file FINAL. 13:38:16 UTC: PULL END: 215 files, 2 mismatch:
  the stale elisa copies logs/gpu0.job and gpu1.job (as in runs 1 to 3b), removed; CHECK_ONLY=1 pull.sh: 213 files, 0 mismatch.
  audit_s3.py: 48 files, 0 problem. fetch_box_logs3c.sh: 6 files, 0 mismatch; leftover3b.log: md5 MATCH.
- 13:39 UTC: cf-528d destroyed by hand (`vastrun-destroy 67894569 cf-528d`): uptime 5 h 24 min, 10.59 USD (runs 3b and 3c),
  plus the download of 924 GB at 2.54 USD/TB (about 2.35 USD). cf-528c (2 x RTX 4090): 25 min, 0.52 USD, plus about 365 GB at
  3.89 USD/TB (about 1.42 USD). Tonk entries retracted (machine cf-528d, the 2 GPU bookings). Credit: 71.64 USD at 13:40 UTC
  (a shared account).
