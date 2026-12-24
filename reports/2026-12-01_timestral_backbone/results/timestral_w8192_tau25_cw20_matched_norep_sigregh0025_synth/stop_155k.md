**155k stop** of `timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth` (the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched negatives, no representation pair, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8756 | 0.5970 | 0.8568 / 0.6285 | 0.8914 / 0.5621 | 0.9104 / 0.5541 |
| 1,024 | 0.9406 | 0.6426 | 0.8787 / 0.6448 | 1.0275 / 0.6582 | 1.0288 / 0.6218 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`, file `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 150k | 0.8903 | -0.0147 (within noise) | 0.6253 | -0.0283 (better) |
| 160k | 0.8864 | -0.0108 (within noise) | 0.6218 | -0.0248 (better) |

Full context curve of the run (GM-MASE / GM-CRPS, score code): 10k 0.8650 / 0.5986 (5642826f), 25k 0.8762 / 0.5969 (5642826f), 50k 0.8833 / 0.5975 (5642826f), 75k 0.8617 / 0.5884 (5642826f), 155k 0.8756 / 0.5970 (04a7ce72).

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0183 against 10k, no divergence. 75k: +0.0000 against 75k, no divergence. 155k: +0.0139 against 75k, no divergence.

**The end of the run at this stop.** The words of the user (UTC, 2026-12-15 08:55:36): "What trains I ment for us, so contrastive. How many steps for the synthetic rows? I think we could stop at 155 000. I am not sure we will need contrastive on synthetic much."

- The head of 155k is not the head of the earlier stops. 155k: D2Z 15k (`train_head.py --schedule linear --steps 15000`), code 04a7ce72 for the head and the 2 scores. 10k to 75k: 30,000 steps with a cosine schedule, score code 5642826f. On the 10k save of `timestral_w8192_align_cov_rep0_d2z80k`, the 2 recipes differ by +0.0009 GM-MASE and +0.0013 GM-CRPS, within noise (`../timestral_w8192_align_cov_rep0_d2z80k/head_schedule_test.md`).
- 155k against 75k: +0.0139 GM-MASE and +0.0086 GM-CRPS, within noise. The 80k steps after 75k gave no measured gain.
- The head trained on cf-513ah from the Hub (10:14 to 12:19 UTC). The 2 scores ran on cf-513v (12:22 to 12:37 UTC): the d192h8 trainer took cf-513ah alone.
- The trainer stopped at 09:02 UTC, at about step 156,600 on cf-513v. Its last losses CSV (last row 156,760) and train.log are on elisa and in S3 (`.../logs/`).
- S3 holds the 19 files of the run on cf-513v (17 backbones, the 155k optimizer file, the 155k head final): `s3_complete_check_155k.txt`. Logs: `stop_155k_logs/`.
