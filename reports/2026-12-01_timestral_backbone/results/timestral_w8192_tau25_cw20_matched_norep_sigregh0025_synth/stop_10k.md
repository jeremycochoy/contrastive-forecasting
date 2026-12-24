**10k stop** of `timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth` (the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched negatives, no representation pair, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8650 | 0.5986 | 0.8321 / 0.6112 | 0.8946 / 0.5861 | 0.9257 / 0.5792 |
| 1,024 | 0.9068 | 0.6233 | 0.8428 / 0.6238 | 0.9872 / 0.6353 | 1.0088 / 0.6101 |

Against the synthetic run `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192) at 10k:

| Context | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| full (8,192) | 0.8668 | -0.0018 (within noise) | 0.6011 | -0.0025 (within noise) |
| 1,024 | 0.8960 | +0.0108 (within noise) | 0.6223 | +0.0010 (within noise) |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 10k | 0.9633 | -0.0983 (better) | 0.6616 | -0.0630 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8650 / 0.5986.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): no stop at 50k or later yet.
