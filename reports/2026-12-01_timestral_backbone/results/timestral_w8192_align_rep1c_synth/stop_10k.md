**10k stop** of `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8668 | 0.6011 | 0.8413 / 0.6209 | 0.8905 / 0.5857 | 0.9124 / 0.5668 |
| 1,024 | 0.8960 | 0.6223 | 0.8526 / 0.6298 | 0.9518 / 0.6273 | 0.9607 / 0.5981 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 10k | 0.9633 | -0.0965 (better) | 0.6616 | -0.0605 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8668 / 0.6011.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): no stop at 50k or later yet.
