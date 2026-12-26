# Runner notes: cf#528 run 3 (run_brief_r3.md)

Brief: /home/jupyter/cf_runs/cf-528/orchestrator/run2/run_brief_r3.md (updated 2026-12-25 ~03:00 UTC). Orchestrator: SendMessage
to `orchestrate: jeremycochoy/contrastive-forecasting#528`. Go: PR #529 comment 8054072359, code 5271b73a (new code files:
train.py, loss.py, model.py, timestral_blocks.py). FLAGS: scripts/run3.env of 5271b73a.
Run: timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregres1_b64_fb64_d2z80k

## Box (the box of run 2)

- cf-528b = vast 67822681 (scripts/runner2/RUNNER_NOTES.md). Destroy at the end of run 3 by hand: `vastrun-destroy 67822681 cf-528b`,
  after the last score on elisa and each save in S3 (sizes and md5). Then retract the Tonk entries (machine cf-528b, 2 bookings).
- Tonk gpu-booking run 3: GPU 0 did:key:z6MkEzSPyS9sstJKytLiuBoqXmrZe69j1cCGMDTxkSJJQU4C, GPU 1 did:key:z6MkHLospo2djvESXtVZen7GvBpyPYiXAWwsf7nMxbnJdbsm.

## Before the trainer

- Code: code_5271b73a on elisa and box, tree md5 0daabdac13e87f788b1b1e1ad45e01ad (setup_box3.sh: with paper/data/gift_eval/seasonal_naive.csv).
- GPU tests of 5271b73a, both GPUs (03:07 UTC): test_kernels 128, test_sigreg_batch 10, test_sigreg_time 6, test_sigreg_residual 9: all pass.
- args_check.py: PASS (against run 1: residual_variance, run_name, sigreg_batch, sigreg_h, sigreg_residual differ; 71 equal).
- Speed (speed_synth3.sh, GPU 0, synthetic rows): run 3 7.95 steps/s, 6,811 MiB; run 2 9.12, 5,443 MiB; run 1 9.62, 5,171 MiB.
- Copy check (start_box.sh): PASS, sha256 6370 of 6370 (03:20 UTC).
- References at 5k (1k): R2 [S64] 0.496 (0.439), run 1 0.905 (0.754), run 2 0.997 (0.931); c [S64] 1.161 (1.078), run 1 0.0117 (0.281),
  run 2 0.0065 (0.085).
- pull.sh: recorded() and in_s3() read all the input (no grep -q), see runner2 notes.

## Run

- 03:21:05 UTC: TRAINER START on GPU 0 (PID 44845, supervise.sh 44755). First lines = [S64]. Stop rule: only a NaN or an inf.
- 03:3x UTC: the 1k and 5k checks (logs/check_5k.txt, logs/latent3.log): L_align 0.069 at 5k; cosines 0.07 / 0.28 / 0.10; R2 0.38;
  c 0.44 (target 0.73). Rate 9.1 steps/s on real rows (run 2: 15.4 on this box). PR comment 8054821053, message sent.
- 04:33 UTC: 10k ts 1.7796 / 1.1994; cosines 0.025 / 0.015 / 0.029, R2 0.23, c 0.61 (20k: 0.011 / -0.015 / 0.033, R2 0.16, c 0.60).
  PR comment 8056037524, message sent.
- 05:19 UTC: 20k ts 1.7037 / 1.1615; cosines 0.011 / -0.015 / 0.033, R2 0.16, c 0.60. PR comment 8057022715, message sent.
- 05:50 UTC: TRAINER END (code 0, 80k). 80k ts 1.8014 / 1.2398, c8192 1.7166 / 1.1841, c1024 1.5763 / 1.0869; cosines at 80k
  0.004 / -0.023 / 0.000, R2 0.11, c 0.60.
- 07:18 UTC: QUEUE END, 15 of 15 scores. 07:24 PULL END; md5 check 213 files, 0 mismatch (after the removal of the stale
  logs/gpu0.job and gpu1.job, as in runs 1 and 2); md5_record.tsv and s3_record.tsv 48 rows for 48 files (the pull.sh fix works);
  audit_s3.py 48 files, 0 problem.
- 07:28 UTC: cf-528b destroyed by hand (vastrun-destroy 67822681 cf-528b): uptime 8 h 46 min, 33.86 USD (runs 2 and 3; the first box 67821915: 5 min, 0.30 USD). Tonk entries retracted (machine cf-528b, the 2 bookings).
