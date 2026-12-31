# Runner notes: the resume of RSphere λ=1/41 with the target of L_align detached from its 40k save to 80k, on cf-528-sgt-l41r (runner14c)

The order of the cf#528 orchestrator (2026-12-31 14:0x UTC, "for the trajectory the user asks for"): resume <run> (the run of runner13,
timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sgtarget_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_
fb64_d2z80k; its 40k STOP came from a content rule that Opus 5.6 high withdrew) from its 40k save to 80k with the same FLAGS
(rsphere_sgtarget.env of b4966d03), then the heads of r2_60k and r2_80k on the box that is free first. Limit 5.0 USD. No stop rule but a
NaN, a crash or the cost. Session `experiment: .../issues/528 [9d7e2f]` (runner14). The trainer writes <run>_r2_*.

## The scripts

runner14c/ is a copy of runner14/ (its RUNNER_NOTES.md gives them) with the run of runner13, the tag sgtarget40k (the puller, the queue)
and the elisa mirror /home/jupyter/cf_runs/cf-528/<run>_resume40k/: box B (runner14b) pulls the 10k and 20k heads into <run>/, and 2
pullers on one mirror overwrite the logs. The changes, each in the first lines of the script:
- start14r.sh: the checks of start13r.sh of runner13 (args_check13.py against run3b.env of b4966d03, part 2 against code_33e5df3d;
  loss = 40 x l_align + the 4 SIGReg terms; no --lambda, no --align-weight), LIMIT 4.0 USD for this box, 7.9 steps/s.
- resume14.sh, pull14.sh (NOTE_K 60 80), credit_gate14.sh, end14.sh (step 5: the final pair of the trainer for any stops), head_saves14.sh,
  score_line14.py: the run, the tag and the mirror. offers14.py: 3.24 h. jobs14.json: the stop 60, limit 4.0 USD. New: collect14c.sh.
- Unchanged copies: of runner14 (setup_box14.sh, box_prep14.sh, gpu_tests14.sh, jobs14.py, fetch_box_logs14.sh, wait14.sh, s3_put.py,
  audit_s3.py, box/, box_files/), of runner13 (args_check13.py, logs/run3b_b4966d03.env).
- <run>_resume40k/ (14:18 UTC): the run files of <run>/ (run.env, score.env, the 9 scripts), checkpoints/<run>_40k.pth and
  _optimizer.pth (md5 cbdf5c0b, d2130ed0 = md5_record.tsv, S3 and permanent/<run>_sgtarget_40k*.pth) and the first CSV; the 2 rows of
  the pair in md5_record.tsv and s3_record.tsv. No files of the STOP of runner13.

## Box

- offers14.py (14:11 UTC): 1 offer passes. cf-528-sgt-l41r = vast 69192587 (offer 65896911, 1 x RTX 5090, host 220936, machine 154988,
  California, 5,818 Mbps, reliability 0.9937): 1.0533 + disk 0.0185 = 1.0719 USD/h, 3.24 h: 3.47 USD. Created 14:11:24 UTC. The kill of
  the runner (14:11 UTC) ended rent14.sh after the create call; the runner did the rest by hand (logs/rent_cf-528-sgt-l41r.log): ssh at
  14:14:47 UTC. Credit 97.63 USD (14:11 UTC). Tonk: the machine and GPU 0.
- setup_box14.sh: GIFT-Eval md5 match, 3 code trees MATCH. GPU tests 146, 15, 14 passed. The stream test: 30 of 30 hashes.

## Run

- start14r.sh (14:19 to 14:26 UTC): the tree md5 ea493827 on both sides; args check PASS; 0.23 USD so far, 3.45 USD at the end; gate
  96.91 - 1.86 h x 3.4341 USD/h (4 boxes) = 90.53 USD >= 3.0. QUEUE START 14:24:21 UTC.
- **The resume: step 40,000** (14:25:16 UTC, PID 7972): "resumed <run>_40k.pth at step 40000", the _r2 CSV from step 40,001. D2Z: the
  save record (linear, 80,000, 1e-3, 10,000) = the FLAGS, rate 5.714e-4 at step 40,001. Row 40,001: loss 45.1583, l_align 0.6046 (the
  first CSV: 48.2520, 0.6635 at the same row counts: new windows). A false STALL alarm at the start (the old CSV). 7.6 steps/s.
- r2_60k on elisa and in S3 at 15:10:56 UTC (md5 781684e6, optimizer 3ae1185c).
- The trainer: 14:25:16 to 15:53:56 UTC (7.6 steps/s), code 0, the _r2 CSV with steps 40,001 to 80,000. r2_80k on elisa and in S3 at
  15:55:17 UTC (md5 e24ddce5, optimizer c559012b), and r2_final. Gate of the r2_60k head: 91.73 - 1.67 h x 3.4341 = 86.00 USD.
- The r2_80k head goes on box B (free first): runner14b/tools/add_r2_80k.sh. Its cost forecast (4.83 USD) was near the limit 5.0: the
  head waited (heads/80k.credit_go in logs/hold_80k/), then GO of the orchestrator at 15:59 UTC with the limit 5.5 USD.
- The r2_60k head: 15:55:17 to 17:15:20 UTC (loss 0.2040 at step 15,000). GM-MASE / GM-CRPS: 32,768 1.6631 / 1.1257; 8,192 1.5942 /
  1.0812; 1,024 1.5307 / 1.0303 (RSphere λ=1/41 at 60k: 1.2243 / 0.8707; 1.2060 / 0.8509; 1.3011 / 0.8876).
- end14.sh (17:26 to 17:29 UTC): PULL END 78 files, 0 mismatch; 22 .pth files on elisa and in S3; audit_s3 0 problems; box logs 15
  files, 0 mismatch; permanent/<run>_80k_final.pth and _80k_final_optimizer.pth (r2_final). BOX DESTROYED 17:28:57 UTC: 3 h 17 min,
  3.52 USD. Tonk: 0 entries left. Credit 86.31 USD after the destroy (97.63 USD before the rent; the drop includes the other boxes).
