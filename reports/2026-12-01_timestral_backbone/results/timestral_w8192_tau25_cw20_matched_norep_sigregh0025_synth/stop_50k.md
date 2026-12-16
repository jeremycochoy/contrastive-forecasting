**50k stop** of `timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth` (the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched negatives, no representation pair, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8833 | 0.5975 | 0.8383 / 0.6123 | 0.9409 / 0.5884 | 0.9510 / 0.5690 |
| 1,024 | 0.9237 | 0.6355 | 0.8494 / 0.6245 | 1.0270 / 0.6756 | 1.0346 / 0.6259 |

Against the synthetic run `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192) at 50k:

| Context | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| full (8,192) | 0.8658 | +0.0175 (within noise) | 0.5900 | +0.0075 (within noise) |
| 1,024 | 0.9281 | -0.0044 (within noise) | 0.6323 | +0.0032 (within noise) |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 50k | 0.9267 | -0.0434 (better) | 0.6387 | -0.0412 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8650 / 0.5986, 25k 0.8762 / 0.5969, 50k 0.8833 / 0.5975.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0183 against 10k, no divergence.

**The decision at this stop** (the orchestrator, 2026-12-14, about 04:17 UTC): no divergence. At full precision, GM-MASE is 0.883311 at 50k and 0.864963 at 10k, so the difference is +0.018348, and the limit is +0.0186. The stop rule of the user needs 2 consecutive divergences. So the run can end at the 160k stop at the earliest. The trainer goes on at its 75k save with no wait: the file go_75k is on cf-513s since 04:18:12 UTC (`elisa_logs/go_75k.log`).
