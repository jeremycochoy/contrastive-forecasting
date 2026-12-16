**50k stop** of `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8658 | 0.5900 | 0.8420 / 0.6141 | 0.8877 / 0.5677 | 0.9081 / 0.5522 |
| 1,024 | 0.9281 | 0.6323 | 0.8611 / 0.6272 | 1.0125 / 0.6603 | 1.0354 / 0.6186 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 50k | 0.9267 | -0.0609 (better) | 0.6387 | -0.0487 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8668 / 0.6011, 25k 0.8608 / 0.5852, 50k 0.8658 / 0.5900.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0050 against 25k, no divergence.
