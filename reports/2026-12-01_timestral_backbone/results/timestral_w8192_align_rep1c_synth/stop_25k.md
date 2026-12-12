**25k stop** of `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8608 | 0.5852 | 0.8357 / 0.6070 | 0.8873 / 0.5674 | 0.9023 / 0.5486 |
| 1,024 | 0.9290 | 0.6354 | 0.8537 / 0.6228 | 1.0335 / 0.6783 | 1.0417 / 0.6274 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 20k | 0.9487 | -0.0879 (better) | 0.6579 | -0.0727 (better) |
| 30k | 0.9160 | -0.0552 (better) | 0.6379 | -0.0527 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8668 / 0.6011, 25k 0.8608 / 0.5852.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): no stop at 50k or later yet.
