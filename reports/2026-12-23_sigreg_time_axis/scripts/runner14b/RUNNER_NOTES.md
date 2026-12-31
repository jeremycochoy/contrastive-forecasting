# Runner notes: the 10k and 20k heads of RSphere λ=1/41 with the target of L_align detached, on cf-528-sgt-l41h (runner14b)

The order of the cf#528 orchestrator (2026-12-31 13:2x UTC, the user: "more heads, one at a time"): the heads of 10k and 20k of
RSphere λ=1/41 detached (<run> = the run of runner13, timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sgtarget_
sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k; it stopped at 40k), with the head and score setup of runner13 and
runner14 (HEAD_CODE c2d3a0da, --covariates --schedule linear --steps 15000, HEAD_LOOKAHEAD 4; SCORE_CODE 33e5df3d; contexts full,
8192, 1024). A second box: runner14 (box A, cf-528-sgt-l100r) makes the 4 heads of RSphere λ=1/100 detached. One run on each box:
one puller and one elisa mirror for each run. Session `experiment: .../issues/528 [9d7e2f]`.

## The scripts

runner14b/ is a copy of runner14/ (its RUNNER_NOTES.md gives them). The changes, each in the first lines of the script:
- pull14.sh, credit_gate14.sh, head_saves14.sh, end14.sh, score_line14.py: the run of runner13 (tag sgtarget). pull14.sh: no SAVE ON
  ELISA event. end14.sh: no trainer pair (HEADS_ONLY=1), and step 1 reads the end file of each score of the stops of jobs14.json
  (run.end of jobs14.py also counts the 3 scores of 40k of runner13: "scores ok 9 of 6").
- offers14.py: 2.95 h. rent14.sh: the label cf-528-sgt-l41h. jobs14.json: the stops 10 and 20, the guard limit 3.5 USD.
- New: start14h.sh (the start of a box with heads only: the tests, the elisa mirror of the run to the box with FINAL and
  logs/run.end moved to logs/heads14b_<UTC>/, the md5 of the 10k and 20k pairs = md5_record.tsv, the cost, the queue, the puller)
  and collect14b.sh (the commit files; the files of runner13 stay).
- Unchanged copies of runner14: setup_box14.sh, box_prep14.sh, gpu_tests14.sh, jobs14.py, fetch_box_logs14.sh, wait14.sh,
  s3_put.py, audit_s3.py, box/, box_files/, tools/sub14.py, tools/release_hold14.sh (not used).

## Box

- offers14.py (logs/offers_first.txt, 13:32 UTC): 3 offers pass. cf-528-sgt-l41h = vast 69186518 (offer 65889290, 1 x RTX 5090,
  host 220936, machine 148215, Maryland, 4,802 Mbps, reliability 0.9959, on demand, no download charge): 0.9333 + disk 0.0185 =
  0.9519 USD/h, 2.95 h: 2.81 USD. Rent 13:32:29 UTC, ssh at 13:34:35 UTC. Driver 595.91.07, CUDA 13.2. Credit 99.13 USD (13:32 UTC).
- Tonk: machine cf-528-sgt-l41h and gpu-booking GPU 0 (tonk.env).
- setup_box14.sh: GIFT-Eval md5 match, the 3 code trees MATCH. GPU tests of b4966d03: 146, 15 and 14 passed. The stream test: 30 of
  30 hashes, 9.82 batches/s; the run folder path 30 of 30 and 20 of 20.
- start14h.sh (13:41 to 13:42 UTC): the mirror to the box, md5 of the tree bec4c31b on both sides; the md5 on the box =
  md5_record.tsv: 10k 81c519f5, optimizer b5cc7fd9; 20k 8727258e, optimizer 650a860d. Cost: 0.16 USD so far, 2.82 USD at the end.
  QUEUE START 13:42:36 UTC.

## Heads and scores

- 10k: credit gate 98.72 - 1.54 h x 2.3622 USD/h (3 running boxes) = 95.09 USD >= 3.0; guard 2.95 USD <= 3.5. Start 13:44:30 UTC.
- 10k: 13:44:30 to 15:00:33 UTC (loss 0.2009 at step 15,000). GM-MASE / GM-CRPS: 32,768 1.5176 / 1.0649; 8,192 1.4903 / 1.0378; 1,024
  1.4746 / 1.0080 (RSphere λ=1/41 at 10k: 1.6413 / 1.1202; 1.5678 / 1.0700; 1.5284 / 1.0239).
- 20k: gate 95.11 - 1.63 h x 3.4341 = 89.51 USD; guard 2.97 USD; 15:00:33 to 16:20:36 UTC (loss 0.2046). 32,768 1.6211 / 1.1216; 8,192
  1.5728 / 1.0890; 1,024 1.5312 / 1.0404 (RSphere λ=1/41 at 20k: 1.6095 / 1.1044; 1.5782 / 1.0786; 1.5470 / 1.0446).
- r2_80k (the order of 14:0x UTC: the resume of runner14c; box B was free first): HOLD on box B at 14:20 UTC (no queue end before the
  save); tools/add_r2_80k.sh at 15:56 UTC: the pair from <run>_resume40k/ (md5 e24ddce5, c559012b = its md5_record.tsv), the stops
  10 20 80, the guard limit 4.6 USD, credit_gate14.sh ORDER=80 (91.53 - 1.68 h x 3.4341 = 85.78 USD) and
  release_hold14.sh N=1. The forecast of the resume (4.83 USD) was near its limit 5.0 USD: heads/80k.credit_go waited in
  logs/hold_80k/ from 15:58 to 15:59 UTC (GO of the orchestrator, limit 5.5 USD). The head: 16:20:36 to 17:43:38 UTC (loss 0.1677).
  32,768 1.3988 / 0.9538; 8,192 1.3569 / 0.9329; 1,024 1.4110 / 0.9686 (RSphere λ=1/41 at 80k: 1.1518 / 0.8199; 1.1413 / 0.8063;
  1.2506 / 0.8522).
- run.end of jobs14.py: "scores ok 12 of 9" (it also counts the 3 scores of 40k of runner13); the step 1 of end14.sh reads the 9 end
  files of the stops: all ok.

## The end

- release_hold14.sh removed HOLD at 17:53:13 UTC. end14.sh (17:54 to 17:56 UTC): PULL END 174 files on elisa, 0 mismatch; 30 .pth
  files on elisa and in S3; audit_s3 0 problems; box logs 15 files, 0 mismatch. BOX DESTROYED 17:55:39 UTC: 4 h 22 min, 4.17 USD
  (about 3.13 USD for the heads of 10k and 20k, about 1.04 USD for the r2_80k head). Tonk: 0 entries left. Credit: 99.13 USD before
  the rent (13:32 UTC), 85.25 USD after the destroy (the drop includes the other boxes).
