**75k stop** of `timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth` (the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched negatives, no representation pair, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8617 | 0.5884 | 0.8312 / 0.6073 | 0.8975 / 0.5721 | 0.9094 / 0.5569 |
| 1,024 | 0.9306 | 0.6436 | 0.8524 / 0.6250 | 1.0394 / 0.7045 | 1.0485 / 0.6351 |

Against the synthetic run `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192) at 75k:

| Context | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| full (8,192) | 0.8733 | -0.0116 (within noise) | 0.5889 | -0.0005 (within noise) |
| 1,024 | 0.9258 | +0.0048 (within noise) | 0.6346 | +0.0090 (within noise) |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 70k | 0.9202 | -0.0585 (better) | 0.6348 | -0.0464 (better) |
| 80k | 0.9043 | -0.0426 (better) | 0.6283 | -0.0399 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8650 / 0.5986, 25k 0.8762 / 0.5969, 50k 0.8833 / 0.5975, 75k 0.8617 / 0.5884.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0183 against 10k, no divergence; 75k: +0.0000 against 75k, no divergence.

**The end of the run at this stop.** The words of the user (UTC, 2026-12-14): 09:27:56 "And let's stop the current synthetic you are training at 80k too.", 09:28:15 "Or 75k if you prefer.", 09:28:28 "no bettter 80k.", then 09:37:28 "I think the current runt raining now can end now. At the current checkpoint that fall." On the last words, the orchestrator ended the run at its 75k save: at 09:38:10 UTC it renamed the file go_75k (`box_files_cf-513s/go_75k.cancelled_by_orchestrator`, `go_75k.cancelled_at`). The trainer stopped right after its 75k save, at 09:53:03 UTC, and stop_loop.sh waited for a go_75k that did not come (`logs/pause_loop.log`). The runner ended stop_loop.sh at 10:00:35 UTC, after the S3 complete check.

- The best stop of the run is 75k (0.8617 / 0.5884), so the divergence test of the user did not end the run. At no stop did it find a divergence.
- S3 holds each backbone from 0k to 75k, the optimizer files of 10k, 25k, 50k and 75k, and the 4 head finals (`s3_complete_check_75k.txt`).
- The orchestrator destroyed cf-513s on 2026-12-14. Its files are on elisa first (46 of 46 with the same md5).
